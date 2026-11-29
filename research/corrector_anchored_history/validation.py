"""Freeze complete and pressure stacks before reading historical forecast targets."""
import csv
from types import SimpleNamespace

import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_conditional_history.donors import assign
from research.corrector_conditional_history.metrics import conditional_rows, summarize_gain
from research.corrector_history_free_refinement.evaluate import RefinementScores, later_period
from research.corrector_incremental_factorial.core import load_head, step_row
from research.corrector_incremental_structure.fit import predict
from research.corrector_incremental_structure.model import inputs, residual
from research.corrector_incremental_structure.validation import confirmation_inventory, reuse_period_cache
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.model import base
from research.corrector_simple_baseline.fit import table
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_window_study.data import ROOT, read_json, tensor_sha

from .diagnostics import fields
from .experiment import fit_queue, preparation
from .references import materialize_norm
from .run import PRIOR
from .stack import full_main, outer_complete, train_view


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build_scopes(study,data,main,plan,reference,basis):
    guard(PRIOR)
    prior_audit=read_json(PRIOR/"artifact_audit.json")
    assert prior_audit["passed"] and prior_audit["freeze_sha256"]==sha(PRIOR/"FROZEN.json")
    prior=read_json(PRIOR/"outer_fits.json")
    groups,views,reuse={},{},{}
    for scope in plan["outer"]:
        print("PRESSURE START",scope,flush=True)
        train,norm,schedule,i0,s3=train_view(study,data,scope,reference,basis)
        held,model,full=outer_complete(study,data,train,norm,scope,reference,basis)
        i0[model["config"]["name"]]=model
        slots,donors=preparation(study.out,scope,train,schedule,plan)
        from research.corrector_incremental_structure.fit import Fits
        engine=Fits(study.out,study.cache,train,None,schedule,basis)
        fitted,prefixes,grads,_=fit_queue(engine,scope,main["selection"]["outer"],slots,plan,main["beta"])
        groups[scope]=dict(training=train.identity,evaluation=held.identity,i0=i0,s3=s3,
                          models=fitted,prefixes=prefixes,donor=donors,gradients=grads,scale=train.scale)
        views[scope]=held
        versions=("I0_TM1","IB_MSE","IB_EN","ID_MSE","ID_EN","ID_TM2")
        reuse[scope]=dict(s3=full,models={"I0_TM1_old" if n=="I0_TM1" else n:prior[scope]["models"][n]
                                         for n in versions})
        for record in reuse[scope]["models"].values():
            checkpoint=ROOT/record["directory"]/record["final"]["checkpoint"]
            assert sha(checkpoint)==record["final"]["sha256"]==prior_audit["checkpoints"][str(checkpoint.relative_to(ROOT))]
        del train,engine
    return groups,views,reuse


def register_assessment(out,groups,plan):
    manifest=read_json(out/"triplet_manifest.json")
    period=read_json(out/"period_plan.json")["chains"]
    later=read_json(out/"later_plan.json")
    def flatten(rows,key):
        return [dict(file=row["file"],re=row["re"],start=start) for row in rows for start in row[key]]
    cohorts=dict(development=manifest["development"]["cases"],historical_test=manifest["test"]["cases"],
                 period=flatten(period,"starts"),period_new=flatten(period,"new_vs_prior_window_study"),
                 period_extended=flatten(later,"starts"))
    for scope,entry in groups.items():
        excluded=set(entry["evaluation"]["excluded"])
        cohorts["holdout_"+scope]=[row for row in manifest["train"]["cases"] if row["file"] in excluded]
    result={}
    for scope,cohort in cohorts.items():
        size=plan["cohorts"][scope]
        assert size is None or size==len(cohort)
        donor=assign(cohort,np.arange(len(cohort)),plan["donor_seed"],plan["donor_slack"])
        result[scope]=dict(windows=[[row["file"],row["start"]] for row in cohort],
                           indices=donor.tolist(),sha256=tensor_sha(donor))
    atomic_json(out/"assessment_donors.json",result)


def freeze(study,main,groups,reuse,plan,reference,exploratory):
    out=study.out
    lineage={"main":read_json(out/"main_lineage.json"),**groups}
    atomic_json(out/"reference_lineage.json",lineage)
    atomic_json(out/"donor_manifest.json",{"main":main["donor"],**{k:v["donor"] for k,v in groups.items()}})
    atomic_json(out/"reuse_audit.json",dict(main={
        k:reference[k] for k in ("i0","old_id","old_candidates","engineering_i0")},outer=reuse))
    register_assessment(out,groups,plan)
    cost=dict(main_heads=len(main["models"]),outer_heads=sum(len(v["models"]) for v in groups.values()),
              prefixes=sum(len(v["prefixes"]) for v in groups.values()),
              references=sum(len(v["s3"])+len(v["i0"]) for v in lineage.values()),explorations=len(exploratory))
    assert cost["references"]<=plan["reference_budget"] and cost["main_heads"]==16 and cost["outer_heads"]<=12
    assert cost["explorations"]<=plan["extension_budget"]
    assert sum(cost.values())<=plan["max_training"]
    extra=("MAIN_FROZEN.json","reference_lineage.json","donor_manifest.json","reuse_audit.json","assessment_donors.json",
           "exploration_decision.json",*(name for name in ("donor_matched.pt","donor_matched.csv","matched_donor_manifest.json")
                                          if (out/name).is_file()),
           *(f"donor_{scope}.{extension}" for scope in groups for extension in ("csv","pt")))
    frozen={**main,"models":{**main["models"],**exploratory},"exploratory":sorted(exploratory),
            "scopes":groups,"reuse":reuse,"training_cost":cost,"bindings":{
        **main["bindings"],**{name:sha(out/name) for name in extra}}}
    if (out/"FROZEN.json").exists():
        assert guard(out)==frozen
    else:
        atomic_json(out/"FROZEN.json",frozen)
    print("FROZEN",sha(out/"FROZEN.json"),cost,flush=True)
    return frozen


def comparisons(main,scope_models):
    def pairs(split,present):
        rules=[("baseline","B","S3"),("baseline","ID_TM2","S3"),("baseline","B","ID_TM2")]
        models=scope_models.get(split,main["models"])
        for name in models:
            if "_shuffle_matched_" in name:
                stage=name.split("_",1)[0]
                rules.extend((("exploratory_matching",name,f"{stage}_shuffle_MSE"),
                              ("exploratory_matching",f"{stage}_MSE",name)))
                continue
            if name.startswith("A0"):
                rules.append(("A0_vs_B",name,"B"))
                continue
            arm,loss=name.rsplit("_",1)
            plain=arm.split("_")[0]+"_"+loss
            rules.extend((("P1",name,"B"),("P2",name,"A0_"+loss)))
            if "_anchor" in arm:
                rules.append(("P6",name,plain))
            if "_shuffle" in arm:
                rules.append(("P5",plain,name))
        for loss in ("MSE","EN"):
            rules.extend((("P3","AE1_"+loss,"AE0_"+loss),("P4","AE0_"+loss,"AR_"+loss)))
        if split in scope_models:
            chosen=main["selection"]["stage_matching"]
            rules.append(("pressure_stage_candidates",chosen["AE1"],chosen["AE0"]))
        for candidate in {main["selection"][p] for p in ("final","selected")}:
            rules.extend(("P7",candidate,other) for other in ("S3","B","I0_TM1_old","ID_TM2","I0_MSE_500"))
        for candidate in models:
            if not candidate.startswith("A0"):
                rules.extend(("existing",candidate,other) for other in ("IB_MSE","IB_EN","ID_MSE","ID_EN"))
        return sorted({row for row in rules if all(x in present for x in row[1:])})
    return pairs


class Assessor:
    def __init__(self,study,basis,book,frozen,plan,reference):
        self.study,self.basis,self.book=study,basis,book
        self.frozen,self.plan,self.reference=frozen,plan,reference
        self.hist,self.interventions,self.checkpoints=[],[],[]
        self.release_identities={}
        self.assessment_donors=read_json(study.out/"assessment_donors.json")
        self.eligible=[]
        self.example=None

    @torch.inference_mode()
    def score(self,view,scope,records,previous=None):
        data=view.data
        cfg_norm=self.study.norm
        fixed=self.frozen["selection"]
        baseline=data.p.double()+view.current
        oracle=baseline+(view.target-view.current)
        oracle_error=float((oracle-data.y.double()).abs().max())
        assert oracle_error<1e-14
        del baseline,oracle
        initial={}
        first=slice(0,1)
        for name,record in records.items():
            row=step_row(record,0)
            cfg=record["config"]["model"]
            net=load_head(record,row,self.basis,data.p.device).eval().requires_grad_(False)
            output=residual(view,first,cfg,net(inputs(view,first,cfg)))
            assert torch.equal(output,view.current[first])
            initial[name]=row["sha256"]
        self.release_identities[scope]=dict(oracle_max_absolute_error=oracle_error,initial_checkpoints=initial)
        recorded=self.assessment_donors[scope]
        assert recorded["windows"]==view.identity["windows"]
        donor=torch.tensor(recorded["indices"],device=view.current.device)
        assert tensor_sha(donor)==recorded["sha256"] and len(donor)==len(data.cases)
        for i,j in enumerate(recorded["indices"]):
            a,b=data.cases[i],data.cases[j]
            assert a["re"]==b["re"] and (i==j or a["file"]!=b["file"])
        can_move=donor!=torch.arange(len(data.cases),device=donor.device)
        old_view=SimpleNamespace(data=data,base=base(data.x,data.p,cfg_norm),current=view.s3.float(),
                                 historical=view.historical.float(),true=view.true,scale=self.study.scale,
                                 target=view.target)
        old=self.reference["old_candidates"] if previous is None else previous
        old_outputs={}
        for name,record in old.items():
            load=load_head(record,record["final"],self.basis,data.p.device)
            old_view.scale=record["config"]["scale"]
            old_outputs[name]=predict(load,old_view,record["config"]["model"])
        if previous is None:
            early=self.reference["engineering_i0"]
            row=step_row(early,500)
            net=load_head(early,row,self.basis,data.p.device)
            old_view.scale=early["config"]["scale"]
            old_outputs["I0_MSE_500"]=predict(net,old_view,early["config"]["model"])
        for policy in ("final","selected"):
            estimates={"Native":torch.zeros_like(view.current),"S3":view.s3,"B":view.current,**old_outputs}
            for name,record in records.items():
                step=self.frozen["models"][name][policy]["step"]
                row=step_row(record,step)
                cfg=record["config"]["model"]
                net=load_head(record,row,self.basis,data.p.device).eval().requires_grad_(False)
                actual=predict(net,view,cfg)
                original_target,truth=view.target,data.y
                try:
                    view.target=original_target.roll(1,0)+.03125
                    data.y=truth.roll(1,0)+.03125
                    assert torch.equal(actual,predict(net,view,cfg))
                finally:
                    view.target,data.y=original_target,truth
                checks=dict(split=scope,arm=name,policy=policy,step=step,sha256=row["sha256"],future_blind=True)
                if cfg["zero_anchor"]:
                    assert torch.equal(predict(net,view,cfg,history_available=False),view.current)
                    checks["zero_anchor_exact"]=True
                estimates[name]=actual
                self.checkpoints.append(checks)
                arm,loss=name.rsplit("_",1)
                if arm in ("AE0","AE1","AE0_shuffle","AE1_shuffle"):
                    estimates[name+"__wrong"]=predict(net,view,cfg,history_ix=donor)
                if cfg["history"] and policy=="final" and name in {fixed["history"],fixed["anchor"],fixed["final"]}:
                    self.intervene(view,scope,name,net,cfg,donor)
            for name,result in estimates.items():
                self.book.add_view(view,scope,name,policy,result,cfg_norm["std"])
                if name not in records or name.startswith("A0"):
                    continue
                control="A0_"+name.rsplit("_",1)[1]
                if control in estimates:
                    self.hist.extend(conditional_rows(scope,name,policy,data.cases,view.target,result,estimates[control],self.basis))
                arm,loss=name.rsplit("_",1)
                fake=arm+"_shuffle_"+loss
                if fake in estimates and name+"__wrong" in estimates:
                    row=[(estimates[k]-view.target).square().mean((1,2,3,4)).tolist()
                         for k in (name,name+"__wrong",fake,fake+"__wrong")]
                    self.eligible.extend(dict(split=scope,policy=policy,arm=name,trajectory=c["file"],
                        start=c["start"],eligible=eligible,correct_correct=a,correct_wrong=b,wrong_correct=d,wrong_wrong=e)
                        for c,eligible,a,b,d,e in zip(data.cases,can_move.tolist(),*row))
            if scope=="development" and policy=="final":
                self.example=view,estimates
        print("SCORED",scope,len(data.cases),flush=True)

    def intervene(self,view,scope,name,net,cfg,donor):
        history=fields(view)[cfg["history_repr"]]
        interventions={"correct":history,"wrong":history[donor],"zero":torch.zeros_like(history),
                       "reverse":history.flip(2),"half":history*.5,"one_and_half":history*1.5}
        for label,value in interventions.items():
            pieces=[]
            ids=torch.arange(len(view.data.cases),device=value.device)
            for ix in ids.split(8):
                fix=net(inputs(view,ix,cfg,intervened=value[ix]))
                pieces.append(residual(view,ix,cfg,fix))
            error=(torch.cat(pieces)-view.target).square().mean((1,3,4))
            self.interventions.extend(dict(split=scope,arm=name,condition=label,trajectory=case["file"],
                re=case["re"],start=case["start"],lead=i,mse=mse) for case,ls in zip(view.data.cases,error.tolist())
                for i,mse in enumerate(ls,1))


def assess(study,main,plan,reference,basis,figures):
    from .extension import run_matching

    data=study.triplets.get("train")
    exploratory=run_matching(study,data,main,plan,reference,basis)
    groups,views,reuse=build_scopes(study,data,main,plan,reference,basis)
    frozen=freeze(study,main,groups,reuse,plan,reference,exploratory)
    native_errors=(data.y.double()-data.p.double()).abs()[:,:,::2,::2,::2]
    book=RefinementScores(basis,[float(torch.quantile(native_errors[:,c].flatten(),.95)) for c in (0,1)])
    del native_errors,data
    assessor=Assessor(study,basis,book,frozen,plan,reference)
    for scope,view in views.items():
        assessor.score(view,"holdout_"+scope,groups[scope]["models"],reuse[scope]["models"])
    for role,scope in (("development","development"),("test","historical_test")):
        data,_,_=study.get(role)
        norm=materialize_norm(main["normalization"],data.p)
        view=full_main(study,data,reference,basis,norm,main["scale"],scope)
        assessor.score(view,scope,frozen["models"])
    reuse_period_cache(study)
    period,provenance=period_data(study,data)
    later=later_period(study,data,period,read_json(study.out/"later_plan.json"))
    new=[i for i,c in enumerate(period.cases) if c["beyond_prior_window"]]
    for cohort,scope in ((period,"period"),(subset(period,new),"period_new"),(later,"period_extended")):
        assessor.score(full_main(study,cohort,reference,basis,norm,main["scale"],scope),scope,frozen["models"])
    inventory=confirmation_inventory(study,read_json(study.out/"period_plan.json"))
    atomic_json(study.out/"period_provenance.json",dict(provenance,independent=inventory))
    outputs=book.write(study.out,{name:name.rsplit("_",1)[0]+"_MSE" for name in frozen["models"]},
                       comparisons(frozen,{"holdout_"+n:r["models"] for n,r in groups.items()}),shard_raw=True)
    summarize_gain(study.out,assessor.hist)
    table(study.out/"history_interventions.csv",assessor.interventions)
    table(study.out/"history_pairing_windows.csv",assessor.eligible)
    from .release import finish
    finish(assessor,outputs,inventory,figures)
