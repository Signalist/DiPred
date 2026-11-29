"""Shared schedules, fixed-loss fitting and development-only selection."""
from collections import Counter
from shutil import copyfile

import torch

from research.corrector.run import sha
from research.corrector_conditional_history.donors import assign
from research.corrector_incremental_factorial.core import load_head, prefix, stamp, step_row
from research.corrector_incremental_structure.fit import Fits
from research.corrector_incremental_structure.model import inputs, labels, spec
from research.corrector_residual_feedback.data import guard, write_tensor
from research.corrector_residual_feedback.run import rms
from research.corrector_simple_baseline.fit import table
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from .references import materialize_norm
from .run import PRIOR, STRUCTURE
from .stack import full_main, outer_complete, train_view


def configuration(arm,beta=0.):
    family=arm.split("_")[0]
    field={"A0":None,"AR":"R","AE0":"E0","AE1":"E1"}[family]
    return dict(spec("I",int(field is not None),{"energy":beta} if beta else {}),
                anchored_stage=True,history_repr=field,zero_anchor="_anchor" in arm)


def preparation(out, scope, view, schedule, plan):
    cases=view.data.cases
    folds=view.fold.tolist()
    design=[dict(case,re=(case["re"],fold)) for case,fold in zip(cases,folds)]
    slots=assign(design,schedule.numpy(),plan["donor_seed"],plan["donor_slack"])
    path=out/f"donor_{scope}.pt"
    if path.exists():
        assert torch.equal(slots,torch.load(path,map_location="cpu",weights_only=True))
    else:
        write_tensor(path,slots)
    counts=Counter(zip(schedule.flatten().tolist(),slots.flatten().tolist()))
    rows=[]
    for (i,j),uses in sorted(counts.items()):
        a,b=cases[i],cases[j]
        assert a["re"]==b["re"] and folds[i]==folds[j] and (i==j or a["file"]!=b["file"])
        rows.append(dict(scope=scope,recipient=i,donor=j,uses=uses,re=a["re"],fold=folds[i],
                         recipient_file=a["file"],donor_file=b["file"],recipient_start=a["start"],donor_start=b["start"],
                         moved=i!=j))
    table(out/f"donor_{scope}.csv",rows)
    energy={}
    fields={"R":view.true,"E0":view.true-view.historical,"E1":view.true-view.historical-view.past_i0}
    for kind,value in fields.items():
        sample=value.square().mean((1,2,3,4)).sqrt().cpu()
        energy[kind]={label:torch.quantile(sample[idx],torch.tensor([.1,.5,.9],dtype=torch.float64)).tolist()
                      for label,idx in (("recipient",schedule.flatten()),("donor",slots.flatten()))}
    record=dict(scope=scope,path=path.name,sha256=sha(path),schedule=tensor_sha(schedule),
                tensor_sha256=tensor_sha(slots),assignments=slots.numel(),moved=sum(r["uses"] for r in rows if r["moved"]),
                unmatched=sorted({r["recipient"] for r in rows if not r["moved"]}),
                time_gap=sum(abs(r["recipient_start"]-r["donor_start"])*r["uses"] for r in rows)/slots.numel(),
                unique_donors=len({r["donor"] for r in rows}),rms_quantiles=energy)
    return slots,record


def gradient_rows(engine, record, donor=None):
    view=engine.train
    cfg=record["config"]["model"]
    net=load_head(record,step_row(record,1000),engine.basis,engine.device)
    rows=[]
    for j in range(1000,1008):
        ix=engine.schedule[j].to(engine.device)
        history_ix=donor[j].to(engine.device) if donor is not None else None
        x=inputs(view,ix,cfg,history_ix=history_ix)
        y=labels(view,ix,cfg)
        estimate=net(x)
        data_loss=(estimate-y).square().mean()
        energy=estimate.square().mean()
        terms=[torch.autograd.grad(loss,tuple(net.parameters()),retain_graph=True) for loss in (data_loss,energy)]
        a,b=[float(torch.cat([v.flatten() for v in term]).norm()) for term in terms]
        assert a>0 and all(torch.isfinite(v).all() for term in terms for v in term)
        rows.append(dict(arm=record["config"]["name"],batch=j,mse_grad=a,energy_grad=b))
    return rows


def fit_queue(engine,scope,names,donors,plan,beta=None):
    fitted,prefixes,diagnostics={},{},[]
    for name in names:
        arm,loss=name.rsplit("_",1)
        base_name=arm+"_MSE"
        donor=donors if "_shuffle" in arm else None
        record=None
        if loss=="EN":
            record=fitted.get(base_name)
            if record is None:
                assert beta is not None
                record=stamp(engine.fit(f"{scope}_{base_name}_prefix",configuration(arm),
                                        donor_plan=donor,end_step=1000),engine.out)
                prefixes[base_name]=record
        cfg=configuration(arm,beta if loss=="EN" else 0.)
        shared=prefix(record,engine.out) if record else None
        fit=stamp(engine.fit(f"{scope}_{name}",cfg,shared=shared,donor_plan=donor),engine.out)
        fitted[name]=fit
        if loss=="MSE" and beta is None:
            assert name=="A0_MSE"
            rows=gradient_rows(engine,fit)
            num=sum(r["mse_grad"] for r in rows)
            den=sum(r["energy_grad"] for r in rows)
            beta=plan["rho"]*num/den if den>max(1e-12,1e-8*num) else plan["beta_fallback"]
            atomic_json(engine.out/"energy_calibration.json",dict(beta=beta,rho=plan["rho"],fallback=den<=max(1e-12,1e-8*num),batches=rows))
        if loss=="EN":
            for row in gradient_rows(engine,record,donor):
                diagnostics.append(dict(row,branch=name,scope=scope,beta=beta,actual_ratio=beta*row["energy_grad"]/row["mse_grad"]))
    return fitted,prefixes,diagnostics,beta


def select(records):
    def choose(names,policy):
        return min(names,key=lambda n:(records[n][policy]["dev_mse"],
                  records[n]["config"]["model"]["history"],records[n]["config"]["model"]["zero_anchor"],
                  records[n][policy]["step"],n))
    accepted=[n for n in records if "_shuffle" not in n]
    by_family={a:choose([n for n in records if n.rsplit("_",1)[0]==a],"final") for a in ("AE0","AE1")}
    history=choose(list(by_family.values()),"final")
    anchor=choose([n for n in accepted if "_anchor" in n],"final")
    outer={"A0_MSE","A0_EN",*by_family.values(),anchor,history.replace("_", "_shuffle_",1)}
    return dict(final=choose(accepted,"final"),selected=choose(accepted,"selected"),
                history=history,anchor=anchor,stage_matching=by_family,outer=sorted(outer,key=lambda n:(n.split("_")[0],n.endswith("_EN"),n)),
                previous="ID_TM2")


def main_fits(study,data,plan,reference,basis):
    train,norm,schedule,i0,s3=train_view(study,data,"main",reference,basis)
    development,_,_=study.get("development")
    dev=full_main(study,development,reference,basis,norm,train.scale,"development")
    slots,donors=preparation(study.out,"main",train,schedule,plan)
    engine=Fits(study.out,study.cache,train,dev,schedule,basis)
    models,prefixes,gradients,beta=fit_queue(engine,"main",plan["candidates"],slots,plan)
    assert not prefixes and len(models)==16
    selection=select(models)
    out=study.out
    for name in ("period_plan.json","later_plan.json"):
        copyfile(PRIOR/name,out/name)
    base=read_json(PRIOR/"FROZEN.json")
    lineage=dict(training=train.identity,development=dev.identity,i0=i0,s3=s3)
    atomic_json(out/"main_lineage.json",lineage)
    atomic_json(out/"selections.json",selection)
    with torch.inference_mode():
        from .diagnostics import training_diagnostics
        replay=full_main(study,data,reference,basis,norm,train.scale,"train_complete_diagnostic_only")
        training_diagnostics(study.out,train,replay,dev,basis)
    signed=("REGISTRATION.json","main_lineage.json","selections.json","energy_calibration.json",
            "donor_main.pt","donor_main.csv","triplet_manifest.json","native_train.json","native_development.json",
            "period_plan.json","later_plan.json","reference_distribution.csv","stage_matching.csv","spatial_matching.csv",
            "mode_matching.csv")
    frozen=dict(models=models,selection=selection,beta=beta,gradients=gradients,donor=donors,
                scale=train.scale,normalization=train.identity["normalization"],
                prior_test_manifest_blob=base["prior_test_manifest_blob"],backbone=base["backbone"],
                basis_sha256=base["basis_sha256"],
                bindings={name:sha(out/name) for name in signed})
    atomic_json(out/"MAIN_FROZEN.json",frozen)
    print("MAIN FROZEN",selection,"beta",beta,flush=True)
    return frozen


def execute(study,action,figures):
    out=study.out
    plan={**read_json(out/"experiment_plan.json"),**read_json(out/"evaluation_plan.json")}
    reference=read_json(out/"reference_plan.json")
    b=STRUCTURE/"temporal_basis.pt"
    assert sha(b)==read_json(PRIOR/"FROZEN.json")["basis_sha256"]
    basis=torch.load(b,map_location="cpu",weights_only=True)
    path=out/"MAIN_FROZEN.json"
    if path.exists():
        main=read_json(path)
        assert all(sha(out/name)==digest for name,digest in main["bindings"].items())
    else:
        data=study.triplets.get("train")
        main=main_fits(study,data,plan,reference,basis)
        del data
    if action=="all":
        from .validation import assess
        assess(study,main,plan,reference,basis,figures)
