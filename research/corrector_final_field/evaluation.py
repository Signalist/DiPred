"""Freeze on development and evaluate exact historical comparator heads."""
from os import link
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_boundary_access.evaluate import BoundaryScorebook
from research.corrector_boundary_access.model import design, historical_residual
from research.corrector_cross_window_spacetime.data import assemble
from research.corrector_cross_window_spacetime.scoring import paired
from research.corrector_cross_window_spacetime.weights import load_archived
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_feedback.model import ARMS, base, encode, predict
from research.corrector_residual_feedback.run import checked_model
from research.corrector_residual_optimization.fit import track_weights
from research.corrector_spacetime_validation.expansion import period_data
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_spacetime_validation.outer import subset
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_transfer_diagnosis.evaluate import independent_score
from research.corrector_window_study.data import read_json

from .loss import verify
from .protocol import CACHE, FEEDBACK, OUT, PRIOR, ROOT, WEIGHTS, certify


BRANCH = "R-endpoint"
PREVIOUS_HEADS = ("R-endpoint_MSE", "R-endpoint_J4", "R-endpoint_FLOW-A")


def reuse_cache(bucket):
    destination = CACHE / bucket
    destination.mkdir(exist_ok=True)
    for source in (CACHE.parent / PRIOR.name / bucket).glob("*"):
        if source.suffix in (".pt", ".json"):
            target = destination / source.name
            if not target.exists():
                link(source, target)


def dev_sets(study):
    original = study.get("development")[0]
    reuse_cache("native")
    rows = read_json(OUT / "development_expansion.json")["rows"]
    expanded = assemble(study, rows, original, "development_extended")
    return original, expanded


def endpoint_input(study, data):
    h = historical_residual(data.x, data.previous_p)
    return design(data.x, data.p, study.norm, study.scale, BRANCH, h)


def final(record):
    row = record["training"][-1]
    assert row["step"] == 6000
    return row


@torch.inference_mode()
def freeze(study, plan, fitted):
    _, audit = certify(PRIOR)
    assert sha(PRIOR / "fits_main.json") == audit["files"]["fits_main.json"]
    historical = read_json(PRIOR / "fits_main.json")["models"]
    feedback, _ = certify(FEEDBACK)
    prior_heads = {name: final(historical[name]) for name in PREVIOUS_HEADS}
    comparison = {}
    for arm in ("A", "B", "E"):
        row = feedback["selections"]["models"][arm]["final"]
        path = str((FEEDBACK / row["checkpoint"]).relative_to(ROOT))
        assert feedback["checkpoints"][row["checkpoint"]] == row["sha256"] == sha(ROOT / path)
        comparison[arm] = row
    assert all(audit["checkpoints"][r["path"]] == sha(ROOT / r["path"]) == r["sha256"] for r in prior_heads.values())
    original, expanded = dev_sets(study)
    assert len(original.cases) == 24 and len(expanded.cases) == 492
    z = endpoint_input(study, expanded)
    rows = []
    for name, record in fitted.items():
        checkpoint = final(record)
        estimate = predict(load_archived(checkpoint,z.device),z,study.scale)
        mse = (expanded.p.double()+estimate.double()-expanded.y.double()).square().mean((1,2,3,4))
        rows.append(dict(arm=name,mse=float((mse*track_weights(expanded)).sum()),checkpoint=checkpoint["sha256"]))
    chosen = min(rows, key=lambda r:(r["mse"],r["arm"]))
    keyed_table(OUT/"development_selection.csv", rows)
    checkpoint_rows = [r for record in fitted.values() for r in record["training"] + record["states"]]
    checkpoint_rows += list(prior_heads.values())
    checkpoints = {r["path"]:r["sha256"] for r in checkpoint_rows}
    for row in comparison.values():
        checkpoints[str((FEEDBACK / row["checkpoint"]).relative_to(ROOT))] = row["sha256"]
    for record in fitted.values():
        p = record["config"]["shared"]
        checkpoints[p["path"]] = p["sha256"]
    assert all(sha(ROOT/p) == d for p,d in checkpoints.items())
    paths = ("protocol.json","development_expansion.json","period_plan.json","later_plan.json",
             "boundary_chronology.json","development_selection.csv","triplet_manifest.json",
             "native_train.json","native_development.json","native_releases_development_extended.json")
    paths += tuple(f"fits/{name}.json" for name in fitted)
    code = {str(p.relative_to(ROOT)):sha(p) for p in Path(__file__).parent.glob("*.py")}
    result = dict(bindings={p:sha(OUT/p) for p in paths}, source=code, checkpoints=checkpoints,
                  chosen=chosen, archived_feedback=comparison, archived_endpoint=prior_heads,
                  new_heads={name:final(record) for name,record in fitted.items()},
                  prior_test_manifest_blob=plan["prior_test_manifest_blob"])
    atomic_json(OUT/"FROZEN.json",result)
    print("FROZEN",sha(OUT/"FROZEN.json"),chosen,flush=True)
    return result


def cohort_outputs(study,data,frozen,teacher):
    z=endpoint_input(study,data)
    current=base(data.x,data.p,study.norm)
    past=getattr(data,"historical_prediction",None)
    if past is None:
        past=predict(teacher,base(data.previous_x,data.previous_p,study.norm),study.cfg["external_rms"])
    history=historical_residual(data.x,data.previous_p)
    fields=history,past,history-past.double()
    yield "Native",0,torch.zeros_like(data.p)
    yield "S3",6000,predict(teacher,current,study.cfg["external_rms"])
    for arm,row in frozen["archived_feedback"].items():
        inp=encode(current,fields,ARMS[arm],study.scale)
        head=checked_model(12,row,FEEDBACK,z.device)
        yield "A-simple" if arm=="A" else arm,row["step"],predict(head,inp,study.scale)
    for name,row in {**frozen["archived_endpoint"],**frozen["new_heads"]}.items():
        yield name,row["step"],predict(load_archived(row,z.device),z,study.scale)


@torch.inference_mode()
def evaluate(study,frozen):
    from .delivery import deliver
    assert frozen==guard(OUT)
    assert all(sha(ROOT/p)==d for key in ("source","checkpoints") for p,d in frozen[key].items())
    original, expanded = dev_sets(study)
    teacher, teacher_sha = full_teacher(study,original.p.device)
    assert not any(p.requires_grad for p in study.triplets.source.backbone.parameters())
    book = BoundaryScorebook()
    proof = []
    choice = frozen["chosen"]["arm"]
    def score(scope,data):
        for arm,step,correction in cohort_outputs(study,data,frozen,teacher):
            book.add(scope,"fixed",arm,data,correction,study.scale,step)
            if arm == choice:
                altered = SimpleNamespace(**vars(data))
                altered.y = data.y.flip(0)+.125
                assert torch.equal(endpoint_input(study,altered),endpoint_input(study,data))
                independent = independent_score(data,correction)
                assert abs(book.scores[-1]["mse"]-independent)<1e-15
                proof.append(dict(split=scope,numpy_mse=independent,future_target_invariant=True))
        print("SCORED",scope,len(data.cases),flush=True)
    score("development",original)
    score("development_extended",expanded)
    held = study.historical()
    reuse_cache("period_native")
    continuous, trace = period_data(study,held)
    late = subset(continuous,[i for i,r in enumerate(continuous.cases) if r["beyond_prior_window"]])
    later = [dict(file=row["file"],re=row["re"],start=step)
             for row in read_json(OUT/"later_plan.json") for step in row["starts"]]
    further = assemble(study,later,continuous,"period_extended")
    unique = SimpleNamespace(cases=continuous.cases+further.cases,
                             **{key:torch.cat((getattr(continuous,key),getattr(further,key)))
                                for key in ("p","x","y","previous_x","previous_p")})
    assert len({(c["file"],c["start"]) for c in unique.cases})==264
    for name,data in (("historical_test",held),("period",continuous),("period_new",late),
                      ("period_extended",further),("historical_unique",unique)):
        score(name,data)
    for name in ("scores","leads","trajectories","regimes","channels","boundary"):
        keyed_table(OUT/f"{name}.csv",getattr(book,name))
    comparisons=[]
    for scope,_,arm in book.track_cells:
        if arm not in WEIGHTS:
            continue
        for control in (*PREVIOUS_HEADS,"Native","S3","A-simple","B","E"):
            a=book.track_cells[scope,"fixed",arm]
            b=book.track_cells[scope,"fixed",control]
            assert set(a)==set(b)
            keys=sorted(a)
            rows=[paired(np.array([a[k][sl].mean() for k in keys]),np.array([b[k][sl].mean() for k in keys]))
                  for sl in (slice(None),slice(0,2),slice(2,None))]
            comparisons.extend(dict(split=scope,arm=arm,control=control,range=label,**row)
                               for label,row in zip(("all","first_two","later"),rows))
    keyed_table(OUT/"contrasts.csv",comparisons)
    with torch.inference_mode(False):
        math=verify()
    atomic_json(OUT/"verification.json",dict(freeze_sha256=sha(OUT/"FROZEN.json"),
                                            math=math,teacher_sha256=teacher_sha,
                                            period=trace,independent=proof,score_count=len(book.scores),
                                            lead_count=len(book.leads)))
    deliver(frozen)
