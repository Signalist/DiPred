"""Run the registered matrix and the two trajectory-isolated pressure cohorts."""
from collections import Counter

import torch

from research.corrector.run import sha
from research.corrector_cross_window_spacetime.archive import verify_prefix
from research.corrector_cross_window_spacetime.selection import pick
from research.corrector_residual_optimization.fit import shared_plan, track_weights
from research.corrector_residual_feedback.run import rms
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import read_json, tensor_sha
from research.corrector_cross_window_spacetime.protocol import VALIDATION

from .data import assemble
from .diagnostics import bias, calibrate, probe_gradients, reachability
from .fit import Trainer, signed_prefix
from .loss import weights_for
from .model import features, network
from .protocol import CHECKPOINTS, OUT, PREVIOUS, PRESSURE, ROOT, STRUCTURES, grid


def row(record,step):
    return next(r for r in record["training"] if r["step"]==step)


def load(record,step,device,initial):
    checkpoint=row(record,step)
    path=ROOT/checkpoint["path"]
    assert sha(path)==checkpoint["sha256"]
    model=network(initial,device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return model.eval()


def archived(scope,aliases,train,z,scale,schedule,mu):
    registry=read_json(PREVIOUS/f"fits_{scope}.json")["models"]
    signed=read_json(PREVIOUS/"artifact_audit.json")
    assert signed["passed"] and signed["freeze_sha256"]==sha(PREVIOUS/"FROZEN.json")
    catalogue={}
    for name,old in aliases.items():
        record=registry[old]
        c=record.get("config",record.get("origin_config"))
        plan=tensor_sha(schedule)
        source=c.get("schedule",c.get("schedule_sha256"))
        assert (c["seed"],c["updates"],c["scale"],source)==(42,6000,scale,plan)
        if "input" in c:
            actual=c["input"]
        elif "inputs" in c:
            actual=c["inputs"]["train"]
        else:
            actual=c["previous_train_input"]
        spec=grid()[name]
        assert c["weights"]==weights_for(spec,mu)
        assert tensor_sha(z[spec["branch"]])==actual
        if "native" in c:
            assert c["native"]==tensor_sha(train.p) and c["target"]==tensor_sha((train.y-train.p)/scale)
        assert [v["step"] for v in record["training"]]==list(CHECKPOINTS)
        for v in record["training"]:
            assert signed["checkpoints"][v["path"]]==v["sha256"]==sha(ROOT/v["path"])
        catalogue[name]=dict(record,reused=True,specification=spec,archive_scope=scope,archive_arm=old)
    return catalogue


def archive_prefix(mse, auxiliary, plan):
    pointer=auxiliary["config"]["shared"]
    checkpoint=row(mse,1000)
    verified=verify_prefix(ROOT/pointer["path"],1000,checkpoint,tensor_sha(plan))
    assert pointer["sha256"]==verified["sha256"]
    assert pointer["training"]==mse["training"][:7]
    return dict(verified,training=mse["training"][:7])


@torch.inference_mode()
def dev_ranking(records, data_sets, design_sets, scale, initial):
    rows=[]
    for name, fit in records.items():
        spec=fit["specification"]
        branch=spec["branch"]
        complexity=(0 if branch=="CR0" else 1 if branch=="R-local" else 2)
        for cp in fit["training"]:
            step=cp["step"]
            if not step:
                continue
            net=load(fit,step,data_sets["extended"].p.device,initial)
            for scope,data in data_sets.items():
                z=design_sets[scope][branch]
                pred=torch.cat([net(x)*scale for x in z.split(8)]).double()
                err=(data.p.double()+pred-data.y.double()).square().mean((1,2,3,4))
                value=float((err*track_weights(data)).sum())
                rows.append(dict(arm=name,scope=scope,step=step,mse=value,history_slots=complexity,
                                 active_terms=len(fit.get("config",fit.get("origin_config"))["weights"]),
                                 checkpoint_sha256=cp["sha256"],
                                 mse_prefix=bool(step<=1000 and spec["objective"]!="MSE")))
        print("RANKED",name,flush=True)
    return rows


def fit_set(scope,specs,train,z,h,scale,plan,init,mu,records,prefixes):
    runners={}
    for name,spec in specs.items():
        if name in records:
            continue
        branch=spec["branch"]
        if branch not in runners:
            runners[branch]=Trainer(scope,train,z[branch],h,scale,plan,init)
        weights=weights_for(spec,mu)
        fitted=runners[branch].fit(name,spec,weights,prefixes.get(branch) if weights else None)
        records[name]=dict(fitted,specification=spec)
        if not weights:
            prefixes[branch]=signed_prefix(fitted)
    assert set(records)==set(specs)
    atomic_json(OUT/f"fits_{scope}.json",dict(models=records))
    return records


def execute(study,train,history,initial,endpoint):
    history,z=features(train,study,study.scale)
    plain=archived("main",{"R-local_MSE":"CR-R-F0000","CR0_J4":"CR0-J4-in",
                           "R-local_J4":"CR-R-F1111","R-local_legacy":"CR-R-J4-cross-add"},
                   train,z,study.scale,study.schedule,{})
    prefix=archive_prefix(plain["R-local_MSE"],plain["R-local_J4"],study.schedule)
    prior=read_json(PREVIOUS/"fits_main.json")["models"]
    cr0_prefix=signed_prefix(prior["CR0-MSE"])
    assert plain["CR0_J4"]["config"]["shared"]["sha256"]==cr0_prefix["sha256"]
    plain["R-endpoint_MSE"]=dict(endpoint,specification=grid()["R-endpoint_MSE"])
    models=[(b,step,load(plain[f"{b}_MSE"],step,train.p.device,initial)) for b in STRUCTURES for step in (1000,6000)]
    reachability(study,train,models)
    probe=[]
    for b,step,net in models:
        probe.extend(dict(branch=b,step=step,**r) for r in probe_gradients(net,train,z[b],history,study.scale,study.schedule))
    keyed_table(OUT/"gradient_diagnostics.csv",probe)
    mu=calibrate([r for r in probe if r["branch"]=="R-local" and r["step"]==1000])
    print("CALIBRATED",mu,flush=True)
    original=study.get("development")[0]
    expanded=assemble(study,read_json(OUT/"development_expansion.json")["rows"],original,"development_extended")
    train_bias,train_stats=bias(train,study.scale,mu,"train")
    dev_bias,dev_stats=bias(expanded,study.scale,mu,"development_extended")
    keyed_table(OUT/"boundary_bias.csv",train_bias+dev_bias)
    keyed_table(OUT/"boundary_statistics.csv",train_stats+dev_stats)
    main=fit_set("main",grid(),train,z,history,study.scale,study.schedule,initial,mu,plain,
                 {"R-local":prefix,"R-endpoint":signed_prefix(endpoint),"CR0":cr0_prefix})
    sets=dict(original=original,extended=expanded)
    dev_design={k:features(v,study,study.scale)[1] for k,v in sets.items()}
    rank=dev_ranking(main,sets,dev_design,study.scale,initial)
    keyed_table(OUT/"development_ranking.csv",rank)
    boundary=[r for r in rank if r["scope"]=="extended" and r["step"]==6000
              and r["arm"] in {f"R-endpoint_{k}" for k in ("legacy","weak-RV","weak-RA","FLOW-A")}]
    selected=pick(boundary,"extended",True)
    choices=dict(extended=pick(rank,"extended",True),early_checkpoint=pick(rank,"extended",False),
                 original=pick(rank,"original",True),pressure=selected,
                 model_checkpoint={name:pick(rank,"extended",False,name)["step"] for name in main})
    atomic_json(OUT/"selections.json",choices)
    print("DEVELOPMENT LOCKED",choices["extended"],selected,flush=True)
    lineage=read_json(VALIDATION/"outer_split_manifest.json")
    groups={"main":main}
    for scope,re in PRESSURE.items():
        plan=lineage[scope]
        active=subset(train,plan["active"])
        assert not {r["file"] for r in active.cases}&set(plan["held_files"])
        assert all(r["re"]!=re for r in active.cases)
        sampling=shared_plan(active)
        scale=rms(active)
        h,z=features(active,study,scale)
        catalog=archived(scope,{"R-local_MSE":"CR-R-F0000","R-local_J4":"CR-R-F1111"},active,z,scale,sampling,mu)
        keys=("R-local_MSE","R-local_J4","R-endpoint_MSE","R-endpoint_J4",selected["arm"])
        groups[scope]=fit_set(scope,{k:grid()[k] for k in keys},active,z,h,scale,sampling,initial,mu,catalog,
                              {"R-local":archive_prefix(catalog["R-local_MSE"],catalog["R-local_J4"],sampling)})
    from .release import freeze
    from .evaluate import evaluate
    evaluate(study,freeze(study,groups,choices))
