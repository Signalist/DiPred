"""Register fixed hypotheses and use the signed previous study as a data source."""
from shutil import copyfile

from research.corrector.run import sha
from research.corrector_cross_window_spacetime.protocol import (
    ANCHORED, FEEDBACK, ROOT, TRANSFER, chronology, window_plan,
)
from research.corrector_residual_feedback.data import guard
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

NAME = "corrector_boundary_access"
OUT = ROOT / "results" / NAME
CACHE = ROOT / ".cache" / NAME
FIGURES = ROOT / ".User" / NAME
PREVIOUS = ROOT / "results/corrector_cross_window_spacetime"
BASE = "55cbac33245dcb467ed9597545b31b950b42c32a"
CHECKPOINTS = (0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000)
PRESSURE = {"upper": 25482, "lower": 8863}
STRUCTURES = ("R-local", "R-endpoint")
OBJECTIVES = ("MSE", "J4", "legacy", "weak-RV", "weak-RA", "FLOW-A")
TERMS = ("magnitude", "direction", "velocity", "acceleration")
COMMON = dict(zip(TERMS, (1., .01, 1., 1.)))
PROBES = (0, 127, 479, 937, 1487, 1987, 3187, 5587)


def grid():
    names = {f"{b}_{x}": dict(branch=b, objective=x) for b in STRUCTURES for x in OBJECTIVES}
    names.update({f"R-endpoint_{tag}-{term}": dict(branch="R-endpoint", objective=tag, term=term)
                  for tag in ("only", "drop") for term in TERMS})
    names.update({f"CR0_{x}": dict(branch="CR0", objective=x) for x in ("J4", "FLOW-A")})
    assert len(names) == 22
    return names


def register(raw):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    receipt = OUT / "REGISTRATION.json"
    if receipt.is_file():
        assert all(sha(OUT / name) == digest for name, digest in read_json(receipt).items())
        return
    frozen = guard(PREVIOUS)
    audit = read_json(PREVIOUS / "artifact_audit.json")
    assert audit["passed"] and audit["freeze_sha256"] == sha(PREVIOUS / "FROZEN.json")
    assert read_json(PREVIOUS / "common_weights.json")["weights"] == COMMON
    scopes = window_plan()
    fresh = chronology(raw, scopes)
    assert read_json(PREVIOUS / "boundary_chronology.json") == fresh
    inventory = ROOT / "results/corrector_distribution_study/CONFIRMATION_INVENTORY.json"
    original = read_json(inventory)
    assert not original["confirmation"]
    assert {r["file"] for r in original["full_local_real_inventory"]} == {f.name for f in raw.glob("*.h5")}
    files = dict(
        hypotheses=dict(P1="Endpoint vs local, matched loss", P2="Weak boundary vs J4", P3="Weak boundary vs legacy",
                        P4="FLOW-A vs weak residual ACC", P5="Geometry x boundary interaction",
                        P6="Four original single terms and removal", P7="FLOW-A with or without history",
                        P8="Fixed references and own MSE"),
        experiment_plan=dict(seed=42, lr=.001, weight_decay=.00001, eta_min=.000001, batch=8, clip=1.,
                             primary_step=6000, prefix_step=1000, steps=CHECKPOINTS, main=grid(), pressures=PRESSURE,
                             pressure_rule="best nonzero endpoint boundary by fixed expanded-development 20-lead MSE",
                             selection="trajectory mean physical MSE, structural then loss complexity then earliest step",
                             calibration=dict(rho=.1, limits=[1e-6,1], epsilon=1e-12, batches=PROBES,
                                              failure="reject nonfinite probe; bounded minimum for vanishing boundary gradient"),
                             budget=dict(expected_full=24, optional_max=6, recovery_max=2, full_limit=32,
                                         prefix_limit=4, total_limit=36)),
        input_contract=dict(normalized_base=["observed", "last_observed_repeat", "native"],
                            local_extras=["full_history", "zero", "zero"],
                            endpoint_extras=["full_history", "last_history_repeat", "history_trend_repeat"],
                            no_history_extras=["zero", "zero", "zero"], channels=12, width=32,
                            kernels=[3,3,3], temporal_support=7, scale="same legal s_R",
                            correction_strength=1, future_inputs=False, denoising=[99,66,33,0]),
        loss_contract=dict(original_weights=COMMON, direction_truth_threshold=.05, direction_norm_floor=.01,
                           velocity_in=19, acceleration_in=18, boundary_RV=19, boundary_RA=18, boundary_FLOWA=18,
                           auxiliary_start=1000, flow="forecast P + s_R*r with observed boundary anchor",
                           history_detached=True),
        data_roles=dict(windows={key:len(value) for key,value in scopes.items()}, training_tracks=46,
                        development_tracks=12, historical_tracks=12, independent_confirmations=[],
                        inventory_sha256=sha(inventory), previous_freeze_sha256=audit["freeze_sha256"],
                        backbone_and_forecast_contract="one zero path and four releases",
                        pressure="Corrector-only trajectory transfer; frozen backbone has seen these regimes"))
    for name, value in files.items():
        atomic_json(OUT / f"{name}.json", value)
    atomic_json(OUT / "boundary_chronology.json", fresh)
    copied = ("development_expansion.json", "period_plan.json", "later_plan.json")
    for name in copied:
        copyfile(PREVIOUS / name, OUT / name)
    names = ("PROTOCOL.md", "boundary_chronology.json", *copied, *(k+".json" for k in files))
    atomic_json(receipt, {name:sha(OUT/name) for name in names})
