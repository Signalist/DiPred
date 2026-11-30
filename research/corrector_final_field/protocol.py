"""Registered matched comparison of joint residual and final-field losses."""
from research.corrector.run import sha
from research.corrector_boundary_access.protocol import COMMON, ROOT
from research.corrector_cross_window_spacetime import data as loader
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

NAME = "corrector_final_field"
OUT = ROOT / "results" / NAME
CACHE = ROOT / ".cache" / NAME
FIGURES = ROOT / ".User" / NAME
PRIOR = ROOT / "results/corrector_boundary_access"
FEEDBACK = ROOT / "results/corrector_residual_feedback"
BASE = "339d622ede0b4aed2c14aff24bd582463664d782"
WEIGHTS = {"Field-J4": COMMON, "Field-J4-0.1": {name: value * .1 for name, value in COMMON.items()}}
STEPS = (1500, 2000, 3000, 4000, 5000, 6000)


def certify(path):
    frozen = guard(path)
    audit = read_json(path / "artifact_audit.json")
    assert audit["passed"] and audit["freeze_sha256"] == sha(path / "FROZEN.json")
    return frozen, audit


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    boundary, audit = certify(PRIOR)
    assert sha(PRIOR / "boundary_chronology.json") == audit["files"]["boundary_chronology.json"]
    plan = dict(
        start_commit=BASE, prior_freeze=sha(PRIOR / "FROZEN.json"),
        losses=WEIGHTS, threshold_scale="physical velocity divided by archived residual RMS, no centering",
        anchor="last two observed frames, fixed; last observed frame immediately precedes current lead 1",
        temporal_counts=[20, 20], seed=42, inherited_prefix=1000, terminal=6000, batch=8,
        architecture="archived R-endpoint", optional="single joint tenth-strength setting",
        comparisons=["Native", "A-simple", "S3", "B", "E", "R-endpoint_MSE", "R-endpoint_J4", "R-endpoint_FLOW-A"],
        selection="minimum trajectory-equal physical MSE on 492 dev windows at step 6000",
        evaluation=["development", "development_extended", "historical_test", "period",
                    "period_new", "period_extended", "historical_unique"],
        fit_source={key:sha(ROOT / key) for key in (
            "research/corrector_final_field/protocol.py", "research/corrector_final_field/loss.py",
            "research/corrector_final_field/train.py")},
        prior_test_manifest_blob=boundary["prior_test_manifest_blob"],
    )
    output = OUT / "protocol.json"
    if output.exists():
        assert read_json(output) == plan
    else:
        atomic_json(output, plan)
    for name in ("boundary_chronology.json", "development_expansion.json", "period_plan.json", "later_plan.json"):
        target = OUT / name
        if not target.exists():
            target.write_bytes((PRIOR / name).read_bytes())
        assert sha(target) == audit["files"][name]
    return plan


def study(raw):
    loader.OUT, loader.CACHE = OUT, CACHE
    return loader.Study(raw)
