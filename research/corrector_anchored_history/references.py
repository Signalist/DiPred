"""Train nested S3 teachers with auditable track exclusions and physical outputs."""
from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_conditional_history.outer import normalization_record, observed_normalization
from research.corrector_residual_feedback.model import base, predict
from research.corrector_residual_feedback.run import references, rms, save_plan
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_spacetime_validation.fit import Fits, atomic_json, load_net
from research.corrector_spacetime_validation.outer import subset
from research.corrector_window_study.data import read_json, tensor_sha

from .registration import REGISTRATION


def indices(data, files):
    wanted=set(files)
    found=[i for i,row in enumerate(data.cases) if row["file"] in wanted]
    assert {data.cases[i]["file"] for i in found}==wanted
    return found


def scope_data(study, data, scope):
    plan=read_json(study.out/"reference_plan.json")["scopes"][scope]
    return plan,subset(data,indices(data,plan["active"]))


def jobs(plan):
    pressure=set(plan["holdout"])
    active=set(plan["active"])
    for fold,entry in enumerate(plan["folds"]):
        held=set(entry["held"])
        own=set(entry["training"])
        assert own.isdisjoint(held|pressure) and own|held==active
        assert set(entry["inner"][0]).isdisjoint(entry["inner"][1])
        assert set(entry["inner"][0]+entry["inner"][1])==own
        yield f"f{fold}_full",own,held|pressure
        for inner,removed in enumerate(entry["inner"]):
            predict=set(removed)
            assert predict<=own
            yield f"f{fold}_i{inner}",own-predict,held|pressure|predict


def train_s3(study, data, scope):
    plan,active=scope_data(study,data,scope)
    digests={name:sha(study.out/name) for name in REGISTRATION}
    registered=study.out/"REGISTRATION.json"
    if registered.exists():
        assert read_json(registered)==digests
    else:
        assert scope=="main"
        atomic_json(registered,digests)
    assert sha(study.out/"triplet_manifest.json")==read_json(study.out/"data_roles.json")["previous_manifest"]
    _,_,init=references()
    runs={}
    for job,files,excluded in jobs(plan):
        name=f"ref_{scope}_s3_{job}"
        assert not files&excluded
        own=subset(active,indices(active,files))
        norm=observed_normalization(own)
        norm_record=normalization_record(norm,files)
        sample=shared_plan(own)
        schedule=save_plan(study.out,name,sample)
        origin=dict(scope=scope,files=sorted(files),excluded=sorted(excluded),normalization=norm_record,
                    schedule=schedule,window_keys=[[c["file"],c["start"]] for c in own.cases])
        engine=Fits(study.out,study.cache,own,base(own.x,own.p,norm),
                    rms(own),sample,init,reference_layout=True)
        record=engine.fit(name,"S3",{},origin=origin,archive_states=True)
        assert record["final"]["step"]==6000
        runs[job]=record
        del engine,own
    atomic_json(study.out/f"s3_reference_{scope}.json",runs)
    print("S3 REFERENCES COMPLETE",scope,len(runs),flush=True)
    return runs


def materialize_norm(record, source):
    return {k:source.new_tensor(record[k]).view(1,2,1,1,1) for k in ("mean","std")}


@torch.inference_mode()
def s3_predictions(study, record, data):
    row=record["final"]
    norm=materialize_norm(record["config"]["origin"]["normalization"],data.p)
    net=load_net(study.out/row["checkpoint"],row["sha256"],"S3",data.p.device,"NCDHW")
    net.eval().requires_grad_(False)
    scale=record["config"]["scale"]
    return (predict(net,base(data.x,data.p,norm),scale),
            predict(net,base(data.previous_x,data.previous_p,norm),scale))


def bind_fields(data, tensors):
    for value in tensors:
        assert value.shape==data.p.shape and torch.isfinite(value).all()
    names=("s3_now","s3_previous","i0_now","i0_previous")
    return dict(fields={k:tensor_sha(v) for k,v in zip(names,tensors)},
                windows=[[r["file"],r["start"]] for r in data.cases])
