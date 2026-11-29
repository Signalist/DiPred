"""Frozen two-stage reference inputs and their nested track provenance."""
from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_conditional_history.outer import normalization_record, observed_normalization
from research.corrector_incremental_factorial.core import load_head, stamp
from research.corrector_incremental_structure.fit import Fits, predict as correction
from research.corrector_incremental_structure.teachers import bundle, full_teacher
from research.corrector_residual_feedback.model import base, predict as s3_forward
from research.corrector_residual_feedback.run import rms, save_plan
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_spacetime_validation.fit import load_net
from research.corrector_spacetime_validation.outer import subset
from research.corrector_window_study.data import ROOT, read_json, tensor_sha

from .references import bind_fields, indices, scope_data, s3_predictions, train_s3
from .run import PRIOR


def fit_i0(study, data, now, past, norm, spec, basis, name, identity):
    schedule=shared_plan(data)
    sampler=save_plan(study.out,name,schedule)
    scale=rms(data)
    normalization=normalization_record(norm,{c["file"] for c in data.cases})
    provenance=dict(nested_i0=True,normalization=normalization,schedule=sampler,**identity)
    view=bundle(data,base(data.x,data.p,norm),now,past,scale,provenance)
    cfg={**spec["config"]["model"],"aux_after":spec["config"]["first"]}
    result=stamp(Fits(study.out,study.cache,view,None,schedule,basis).fit(name,cfg),study.out)
    assert result["final"]["step"]==6000
    return result,dict(norm=normalization,schedule=sampler)


@torch.inference_mode()
def i0_fields(data, now, past, norm, spec, basis):
    cfg=spec["config"]["model"]
    net=load_head(spec,spec["final"],basis,data.p.device).eval().requires_grad_(False)
    views=[SimpleNamespace(data=data,base=base(x,p,norm),current=s3,scale=spec["config"]["scale"])
           for x,p,s3 in ((data.x,data.p,now),(data.previous_x,data.previous_p,past))]
    return tuple(correction(net,view,cfg)-view.current.double() for view in views)


@torch.inference_mode()
def stage_view(data, fields, norm, scale, identity, fold=None):
    now,past,i_now,i_past=(r.double() for r in fields)
    base_residual=now+i_now
    view=bundle(data,base(data.x,data.p,norm),base_residual,past,scale,identity)
    view.s3,view.past_i0,view.fold=now,i_past,fold
    native=data.p.double()
    assert (native+base_residual+(view.target-base_residual)-data.y.double()).abs().max()<1e-14
    return view


def inner_reference_fields(study, data, fold, entry, pressure, records):
    now,past=(torch.empty_like(data.p) for _ in range(2))
    parents=[]
    assigned=set()
    for k,files in enumerate(entry["inner"]):
        teacher=records[f"f{fold}_i{k}"]
        slots=indices(data,files)
        assert assigned.isdisjoint(slots)
        assigned.update(slots)
        assert set(teacher["config"]["origin"]["files"]).isdisjoint(files+entry["held"]+pressure)
        a,b=s3_predictions(study,teacher,subset(data,slots))
        now[slots],past[slots]=a,b
        parents.append(dict(s3=teacher["config"]["name"],predicted=files,
                            current=tensor_sha(a),previous=tensor_sha(b)))
    assert len(assigned)==len(data.cases)
    return now,past,parents


def train_view(study, all_data, scope, reference_plan, basis):
    plan,data=scope_data(study,all_data,scope)
    s3=train_s3(study,all_data,scope)
    now,past=(torch.empty_like(data.p) for _ in range(2))
    i_now,i_past=(torch.empty_like(data.p,dtype=torch.float64) for _ in range(2))
    group=torch.full((len(data.cases),),-1,dtype=torch.long)
    refs, i0_records={},{}
    for fold,entry in enumerate(plan["folds"]):
        target_ids=indices(data,entry["held"])
        own=subset(data,indices(data,entry["training"]))
        target=subset(data,target_ids)
        norm=observed_normalization(own)
        fit_s3,fit_past,internal=inner_reference_fields(study,own,fold,entry,plan["holdout"],s3)
        top=s3[f"f{fold}_full"]
        assert top["config"]["origin"]["files"]==entry["training"]
        name=f"ref_{scope}_i0_f{fold}"
        ident=dict(files=entry["training"],excluded=sorted(entry["held"]+plan["holdout"]),parents=internal)
        ref,provenance=fit_i0(study,own,fit_s3,fit_past,norm,reference_plan["i0"],basis,name,ident)
        a,b=s3_predictions(study,top,target)
        c,d=i0_fields(target,a,b,norm,ref,basis)
        assert (group[target_ids]==-1).all()
        group[target_ids]=fold
        now[target_ids],past[target_ids],i_now[target_ids],i_past[target_ids]=a,b,c,d
        i0_records[name]=ref
        refs[str(fold)]=dict(held=entry["held"],i0=name,i0_sha256=ref["final"]["sha256"],
                              full_s3=top["config"]["name"],s3_sha256=top["final"]["sha256"],
                              **ident,**provenance,**bind_fields(target,(a,b,c,d)))
    assert (group>=0).all()
    fields=now,past,i_now,i_past
    norm=observed_normalization(data)
    schedule=shared_plan(data)
    ident=dict(scope=scope,training=plan["active"],pressure=plan["holdout"],folds=refs,
               normalization=normalization_record(norm,plan["active"]),schedule=save_plan(study.out,scope,schedule),
               **bind_fields(data,fields))
    return stage_view(data,fields,norm,rms(data),ident,group),norm,schedule,i0_records,s3


@torch.inference_mode()
def full_main(study,data,reference_plan,basis,norm,scale,scope):
    teacher,digest=full_teacher(study,data.p.device)
    native_norm=study.norm
    s3_scale=study.cfg["external_rms"]
    a=s3_forward(teacher,base(data.x,data.p,native_norm),s3_scale)
    if scope in ("development","historical_test"):
        b=data.historical_prediction
    else:
        b=s3_forward(teacher,base(data.previous_x,data.previous_p,native_norm),s3_scale)
    spec=reference_plan["i0"]
    c,d=i0_fields(data,a,b,native_norm,spec,basis)
    fields=a,b,c,d
    ident=dict(scope=scope,complete=True,s3_sha256=digest,i0_sha256=spec["final"]["sha256"],
               **bind_fields(data,fields))
    return stage_view(data,fields,norm,scale,ident)


def outer_complete(study, data, train, norm, scope, reference_plan,basis):
    active=train.data
    held=subset(data,indices(data,train.identity["pressure"]))
    frozen,proof=read_json(PRIOR/"FROZEN.json"),read_json(PRIOR/"artifact_audit.json")
    assert proof["passed"] and proof["freeze_sha256"]==sha(PRIOR/"FROZEN.json")
    assert sha(PRIOR/"teacher_lineage.json")==frozen["bindings"]["teacher_lineage.json"]
    previous=read_json(PRIOR/"teacher_lineage.json")["outer"][scope]
    full=next(row for row in previous["refs"] if row["fold"]==4)
    assert full["train_files"]==train.identity["training"] and full["held_files"]==train.identity["pressure"]
    archive=ROOT/full["verified_checkpoint"]
    source=archive.parent.parent
    archive_proof=read_json(source/"artifact_audit.json")
    assert archive_proof["passed"] and archive_proof["freeze_sha256"]==sha(source/"FROZEN.json")
    assert sha(archive)==full["final_sha256"]==archive_proof["checkpoints"][full["verified_checkpoint"]]
    recipe=read_json(source/"fits"/(full["run"]+".json"))
    cfg=recipe["config"]
    assert recipe["final"]["step"]==6000 and recipe["final"]["sha256"]==full["final_sha256"]
    assert cfg["layout"]=="NCDHW" and cfg["scale"]==full["scale"]
    assert cfg["origin"]["files"]==full["train_files"] and cfg["inputs"]==full["training_inputs"]
    inputs=dict(train=tensor_sha(base(active.x,active.p,study.norm)),
                target=tensor_sha((active.y-active.p)/full["scale"]),development=None)
    assert inputs==cfg["inputs"]
    net=load_net(archive,full["final_sha256"],"S3",data.p.device,"NCDHW").eval().requires_grad_(False)
    name=f"ref_{scope}_i0_complete"
    ref,meta=fit_i0(study,active,train.s3.float(),train.historical.float(),norm,reference_plan["i0"],basis,name,
                    dict(files=full["train_files"],excluded=full["held_files"],parents=train.identity["folds"]))
    with torch.inference_mode():
        a,b=(s3_forward(net,base(x,p,study.norm),full["scale"])
             for x,p in ((held.x,held.p),(held.previous_x,held.previous_p)))
        c,d=i0_fields(held,a,b,norm,ref,basis)
    assert tensor_sha(b)==full["prediction_sha256"]
    ident=dict(scope=scope,reference_i0=name,s3_checkpoint=full["verified_checkpoint"],s3_sha256=full["final_sha256"],
               i0_sha256=ref["final"]["sha256"],excluded=full["held_files"],training=full["train_files"],
               **meta,**bind_fields(held,(a,b,c,d)))
    return stage_view(held,(a,b,c,d),norm,train.scale,ident),ref,full
