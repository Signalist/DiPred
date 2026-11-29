"""Reconstruct certified reference outputs without invoking a reference trainer."""
from types import SimpleNamespace

import torch

from research.corrector.run import sha
from research.corrector_anchored_history.experiment import configuration
from research.corrector_anchored_history.references import bind_fields, indices, materialize_norm, s3_predictions
from research.corrector_anchored_history.stack import full_main, i0_fields, inner_reference_fields, stage_view
from research.corrector_conditional_history.outer import normalization_record, observed_normalization
from research.corrector_incremental_factorial.core import prefix, stamp
from research.corrector_incremental_structure.fit import Fits
from research.corrector_residual_feedback.run import rms, save_plan
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_window_study.data import ROOT, read_json, tensor_sha

from .protocol import ANCHORED, OUT


def load_archive():
    audit = read_json(OUT/"reference_reuse_audit.json")
    for name, digest in audit["archive"].items():
        assert sha(ANCHORED/name) == digest, name
    for item in audit["weights"].values():
        assert sha(ROOT/item["checkpoint"]) == item["sha256"], item["checkpoint"]
    return audit["lineage"], read_json(ANCHORED/"reference_plan.json"), read_json(ANCHORED/"FROZEN.json")


def basis_from(archive):
    path = ROOT/"results/corrector_incremental_structure/temporal_basis.pt"
    assert sha(path) == archive["basis_sha256"]
    return torch.load(path,map_location="cpu",weights_only=True)


@torch.inference_mode()
def fold_fields(data,fold,lineage,basis):
    identity = lineage["training"]["folds"][str(fold)]
    s3 = lineage["s3"][f"f{fold}_full"]
    i0 = lineage["i0"][identity["i0"]]
    files = {r["file"] for r in data.cases}
    assert files.isdisjoint(identity["files"])
    assert i0["final"]["sha256"] == identity["i0_sha256"]
    assert s3["final"]["sha256"] == identity["s3_sha256"]
    current,past = s3_predictions(SimpleNamespace(out=ANCHORED),s3,data)
    norm = materialize_norm(identity["norm"],data.p)
    now,previous = i0_fields(data,current,past,norm,i0,basis)
    fields = current,past,now,previous
    return fields,dict(reference=f"ref{fold}",s3_sha256=identity["s3_sha256"],i0_sha256=identity["i0_sha256"],
                       **bind_fields(data,fields))


def training_view(study,data,fold,lineage,reference,basis):
    plan = reference["scopes"]["main"]["folds"][fold]
    own = subset(data,indices(data,plan["held"]))
    source = lineage["training"]["folds"][str(fold)]
    if not (OUT/f"reference_inputs_ref{fold}.json").exists():
        upstream = subset(data,indices(data,plan["training"]))
        a,b,identities = inner_reference_fields(SimpleNamespace(out=ANCHORED),upstream,fold,plan,[],lineage["s3"])
        assert identities == source["parents"]
        archived_norm = observed_normalization(upstream)
        assert normalization_record(archived_norm,plan["training"]) == source["norm"]
        i0_input = lineage["i0"][source["i0"]]["config"]["inputs"]
        assert tensor_sha(a) == i0_input["current"] and tensor_sha(b) == i0_input["previous"]
        del upstream,a,b
    fields,ident = fold_fields(own,fold,lineage,basis)
    assert ident["fields"] == source["fields"] and ident["windows"] == source["windows"]
    norm = observed_normalization(own)
    schedule = shared_plan(own)
    positions = {r["file"] for r in own.cases}
    ident = dict(ident, normalizer=normalization_record(norm,positions), reference_chain=source,
                 schedule=save_plan(study.out,f"fixed_ref{fold}",schedule), scale=rms(own))
    ident["window_draws"] = schedule.numel()
    ident["draws_per_window"] = schedule.numel()/len(own.cases)
    atomic_json(OUT/f"reference_inputs_ref{fold}.json",ident)
    return stage_view(own,fields,norm,ident["scale"],ident),schedule


def development_views(study,dev,lineage,reference,archive,basis):
    norm = materialize_norm(archive["normalization"],dev.p)
    standard = full_main(study,dev,reference,basis,norm,archive["scale"],"development")
    assert standard.identity == lineage["development"]
    result = {"full":standard}
    for fold in range(2):
        fields,ident = fold_fields(dev,fold,lineage,basis)
        result[f"ref{fold}"] = stage_view(dev,fields,norm,archive["scale"],ident)
    return result


def mixed_training(data,lineage,reference,archive,basis):
    tensors = [torch.empty_like(data.p,dtype=d) for d in (torch.float32,torch.float32,torch.float64,torch.float64)]
    group = torch.full((len(data.cases),),-1,dtype=torch.long)
    for fold,entry in enumerate(reference["scopes"]["main"]["folds"]):
        ids = indices(data,entry["held"])
        local,ident = fold_fields(subset(data,ids),fold,lineage,basis)
        expected = lineage["training"]["folds"][str(fold)]
        assert ident["fields"] == expected["fields"] and ident["windows"] == expected["windows"]
        assert (group[ids]<0).all()
        group[ids] = fold
        for dest,value in zip(tensors,local):
            dest[ids] = value
    identity = lineage["training"]
    assert (group>=0).all() and bind_fields(data,tensors)["fields"] == identity["fields"]
    norm = materialize_norm(archive["normalization"],data.p)
    return stage_view(data,tensors,norm,archive["scale"],identity,group)


def fit_fixed_references(study,train,dev,lineage,reference,archive,basis):
    models = {}
    beta = read_json(OUT/"experiment_plan.json")["beta"]
    assert beta == archive["beta"]
    for fold in range(2):
        view,schedule = training_view(study,train,fold,lineage,reference,basis)
        engine = Fits(OUT,study.cache,view,None,schedule,basis)
        recipes = {}
        for arm in ("A0","AE0"):
            name = f"{arm}_EN_ref{fold}"
            warm = stamp(engine.fit(f"{arm}_MSE_ref{fold}_prefix",configuration(arm),end_step=1000),OUT)
            shared = prefix(warm,OUT)
            trained = stamp(engine.fit(name,configuration(arm,beta),shared=shared),OUT)
            assert warm["final"]["step"] == 1000 and trained["final"]["step"] == 6000
            assert trained["config"]["shared"] == warm["states"][-1]["sha256"]
            recipes[name] = dict(reference=f"ref{fold}",prefix=warm,head=trained)
        models.update(recipes)
        atomic_json(OUT/f"reference_fits_ref{fold}.json",recipes)
        del view,engine
    atomic_json(OUT/"reference_fits.json",models)
    print("REFERENCE FITS COMPLETE",len(models),flush=True)
    return models
