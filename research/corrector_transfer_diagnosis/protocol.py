"""Register identities and time blocks before any new training or scoring."""
from shutil import copyfile

from research.corrector.run import sha
from research.corrector_anchored_history.release import audit_lineage
from research.corrector_residual_feedback.data import LABELS, guard
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import ROOT, read_json

NAME = "corrector_transfer_diagnosis"
OUT = ROOT/"results"/NAME
CACHE = ROOT/".cache"/NAME
FIGURES = ROOT/".User"/NAME
ANCHORED = ROOT/"results/corrector_anchored_history"
BASE = "1177129ac205264e0f5366ec3cfda2dd34037198"
FOCAL = ("B", "A0_EN", "AE0_EN", "AE1_EN", "ID_EN", "ID_TM2")
HISTORICAL = {"historical_test":24, "period":96, "period_new":48, "period_extended":168}
STEPS = (0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000)
REQUIRED = ("PROTOCOL.md", "hypotheses.json", "experiment_plan.json", "data_roles.json",
            "evaluation_plan.json", "reference_reuse_audit.json", "development_expansion.json",
            "period_plan.json", "later_plan.json", "triplet_manifest.json")


def certify(directory, files):
    audit = read_json(directory/"artifact_audit.json")
    digest = sha(directory/"FROZEN.json")
    assert audit["passed"] and audit["freeze_sha256"] == digest
    result = {"FROZEN.json":digest}
    for file in files:
        result[file] = sha(directory/file)
        assert result[file] == audit["files"][file]
    return result, audit


def development_plan(study):
    old = study.triplets.plan["development"]["cases"]
    prior = {(c["file"], c["start"]) for c in old}
    tracks = {c["file"] for c in old}
    assert len(old) == 24 and len(tracks) == 12
    assert tracks.isdisjoint(c["file"] for c in study.triplets.plan["test"]["cases"])
    result = []
    for item in sorted(study.triplets.source.records["development"], key=lambda row:row["file"]):
        file = item["file"]
        assert file in tracks
        original = [start for name,start in prior if name == file]
        assert len({s % 20 for s in original}) == 1
        offset = original[0] % 20
        first = 20+offset
        grid = list(range(first,item["frames"]-39,20))
        assert set(original) <= set(grid)
        for i,start in enumerate(grid):
            known = (file,start) in prior
            overlaps = [s for s in original if abs(s-start)<20 and s!=start]
            result.append(dict(file=file,re=item["re"],frames=item["frames"],start=start,
                               earlier=[start-20,start],history=[start,start+20],target=[start+20,start+40],
                               issue_frame=start+20,score_frame=start+40,original=known,
                               block=("early","middle","late")[min(2,3*i//len(grid))],overlapping_targets=overlaps))
    assert not any(row["overlapping_targets"] for row in result)
    return dict(unit="frame index", interval=20, original=len(old), tracks=len(tracks),
                added=len(result)-len(old), rows=result)


def register(study):
    registration = OUT/"REGISTRATION.json"
    if registration.is_file():
        assert all(sha(OUT/name)==sig for name,sig in read_json(registration).items())
        return
    bundle, audit = certify(ANCHORED, ("PROTOCOL.md","reference_plan.json","reference_lineage.json",
        "reuse_audit.json","scores.csv","leads.csv","training.csv","triplet_manifest.json","period_plan.json",
        "later_plan.json","verification.json","stage_matching.csv","reference_distribution.csv"))
    anchored = guard(ANCHORED)
    lineage = audit_lineage(ANCHORED, anchored)
    assert sha(OUT/"triplet_manifest.json") == bundle["triplet_manifest.json"]
    identities = {}
    for record in (*lineage["main"]["s3"].values(), *lineage["main"]["i0"].values()):
        row = record["final"]
        file = ANCHORED/row["checkpoint"]
        key = str(file.relative_to(ROOT))
        assert sha(file) == row["sha256"] == audit["checkpoints"][key]
        identities[record["config"]["name"]] = dict(checkpoint=key,sha256=row["sha256"],config_hash=record["config_hash"])
    atomic_json(OUT/"reference_reuse_audit.json",dict(archive=bundle,weights=identities,
                lineage=lineage["main"],outer_evaluation={k:lineage[k]["evaluation"] for k in ("upper","lower")},
                deployment=read_json(ANCHORED/"reuse_audit.json")["main"]["i0"],native=anchored["backbone"],
                no_new_reference_training=True))
    for file in ("period_plan.json","later_plan.json"):
        copyfile(ANCHORED/file,OUT/file)
    expansion = development_plan(study)
    atomic_json(OUT/"development_expansion.json",expansion)
    atomic_json(OUT/"hypotheses.json",dict(
        P1="AE0_EN minus B by track, window and lead",P2="AE0_EN minus matched-loss A0_EN",
        P3="AE1_EN minus AE0_EN",P4="Same head under matched and switched frozen references",
        P5="Original and expanded development selection under temporal transfer",
        P6="Prespecified development-side gated modification versus original and A0",
        P7="Finalist versus B, S3 and archived ID in accuracy and latency",
        P8="Coverage over time, tracks and pressure regimes"))
    atomic_json(OUT/"experiment_plan.json",dict(seed=42,steps=STEPS,beta=anchored["beta"],batch=8,
        reference_heads=[f"{arm}_EN_ref{k}" for k in range(2) for arm in ("A0","AE0")],
        fixed_head_updates=6000,shared_updates=1000,reference_training=0,full_head_budget=8,prefix_budget=8,
        exploration=dict(max_full_heads=4,
            boundary="Require repeated train and development lead-2 loss with a verified temporal boundary mechanism",
            energy="Require lead-2 loss in both train and development, positive alignment and repairable excessive energy in both",
            reference="Require matching preference for incremental gains in both folds when switched to deployment, with a legal paired intervention",
            stopping="No tuning after freeze. Prefer no extension when diagnostics do not jointly pass a gate.")))
    atomic_json(OUT/"data_roles.json",dict(base=BASE,archived_studies=("anchored_history","conditional_history",
        "remaining_residual_transfer","history_free_refinement","incremental_factorial","incremental_structure"),
        train=dict(windows=822,tracks=46),development=dict(windows=24,tracks=12,additional=expansion["added"]),
        historical=HISTORICAL,pressure={"upper":25482,"lower":8863,"archived_other":[17812,12698]},
        independent_tracks=0,repeated_holdouts=True))
    atomic_json(OUT/"evaluation_plan.json",dict(focal=FOCAL,trajectory_weighting="equal",seed=42,bootstrap=10000,
        rules=dict(old="original development fixed 6000",extended="expanded development fixed 6000",
                   early="expanded development registered checkpoints",ties="simpler then earlier"),
        references=["ref0","ref1","full"],reference_comparison="switch both current and previous fields",
        observable_bins=[1/3,2/3],lead=list(range(1,21)),native_denoising_labels=LABELS,
        no_new_held_analysis_before_freeze=True,latency=dict(seed=42,warmup=5,repeats=25)))
    atomic_json(registration,{f:sha(OUT/f) for f in REQUIRED})
    print("REGISTERED", len(expansion["rows"]),"development windows",expansion["added"],"added",flush=True)
