"""Load historical and pressure cohorts only after the new freeze is verified."""
import csv

import torch

from research.corrector.run import sha
from research.corrector_anchored_history.references import bind_fields, indices, materialize_norm
from research.corrector_anchored_history.stack import full_main, i0_fields, stage_view
from research.corrector_history_free_refinement.evaluate import later_period
from research.corrector_incremental_structure.validation import reuse_period_cache
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.model import base, predict
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_spacetime_validation.fit import load_net
from research.corrector_spacetime_validation.outer import subset
from research.corrector_window_study.data import ROOT, read_json

from .candidates import CONDITIONAL
from .protocol import ANCHORED, HISTORICAL, OUT
from .time_data import add_times


@torch.inference_mode()
def temporal_views(study,frozen,reference,basis):
    assert frozen==guard(OUT)
    old,_,_=study.get("test")
    reuse_period_cache(study)
    period,provenance=period_data(study,old)
    new=subset(period,[i for i,r in enumerate(period.cases) if r["beyond_prior_window"]])
    extended=later_period(study,old,period,read_json(OUT/"later_plan.json"))
    dates={"historical_test":old,"period":period,"period_new":new,"period_extended":extended}
    assert {key:len(value.cases) for key,value in dates.items()}==HISTORICAL
    identities={k:{(r["file"],r["start"]) for r in v.cases} for k,v in dates.items()}
    assert identities["historical_test"]<=identities["period"] and identities["period_new"]<=identities["period"]
    assert not identities["period"]&identities["period_extended"]
    norm=materialize_norm(frozen["normalization"],old.p)
    for key,data in dates.items():
        yield key,full_main(study,add_times(study,data),reference,basis,norm,frozen["scale"],key)


@torch.inference_mode()
def pressure_views(study,archive,basis):
    lineage=read_json(ANCHORED/"reference_lineage.json")
    signed=read_json(ANCHORED/"artifact_audit.json")
    assert sha(ANCHORED/"reference_lineage.json")==signed["files"]["reference_lineage.json"]
    data=study.triplets.get("train")
    for scope in ("upper","lower"):
        chain=lineage[scope]
        valid=chain["evaluation"]
        held=add_times(study,subset(data,indices(data,valid["excluded"])))
        row=archive["reuse"][scope]["s3"]
        assert row["verified_checkpoint"]==valid["s3_checkpoint"] and row["final_sha256"]==valid["s3_sha256"]
        witness=ROOT/valid["s3_checkpoint"]
        assert sha(witness)==valid["s3_sha256"]
        s3=load_net(witness,valid["s3_sha256"],"S3",held.p.device,"NCDHW").eval().requires_grad_(False)
        current,past=(predict(s3,base(x,p,study.norm),row["scale"]) for x,p in ((held.x,held.p),(held.previous_x,held.previous_p)))
        i0=chain["i0"][valid["reference_i0"]]
        assert i0["final"]["sha256"]==valid["i0_sha256"]
        norm=materialize_norm(valid["norm"],held.p)
        inc_now,inc_past=i0_fields(held,current,past,norm,i0,basis)
        fields=current,past,inc_now,inc_past
        audit=bind_fields(held,fields)
        assert all(audit[k]==valid[k] for k in audit)
        view=stage_view(held,fields,norm,archive["scopes"][scope]["scale"],valid)
        pairs={name:dict(spec=m,kind="anchored",fixed=m["final"]["step"],archived_early=archive["models"][name]["selected"]["step"])
               for name,m in archive["scopes"][scope]["models"].items()}
        pairs.update({name:dict(spec=m,kind="legacy",fixed=m["final"]["step"],archived_early=m["final"]["step"])
                      for name,m in archive["reuse"][scope]["models"].items()})
        yield f"holdout_{scope}",view,pairs


def pressure_archive():
    archive=read_json(CONDITIONAL/"artifact_audit.json")
    file=CONDITIONAL/"holdout_results.csv"
    assert archive["passed"] and sha(file)==archive["files"][file.name]
    with file.open(newline="") as handle:
        return [dict(r,archive="conditional_history",baseline_identity="legacy I0; no third-stage B in this archive")
                for r in csv.DictReader(handle) if r["arm"] in ("Native","S3","I0_TM1","ID_EN","ID_TM2","IB_EN")]
