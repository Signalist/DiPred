"""Freeze data roles and method contracts before observing study outcomes."""

from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np

from research.corrector.run import sha
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import ROOT, read_json

from .loss import BOUNDARY, TERMS
from .math_verification import verify_math
from .matrix import CHECKPOINTS, PRESSURE, grid, pressure_grid
from .model import BRANCHES

NAME = "corrector_cross_window_spacetime"
OUT = ROOT / "results" / NAME
CACHE = ROOT / ".cache" / NAME
FIGURES = ROOT / ".User" / NAME
RESULTS = ROOT / "results"
BASE = "eb937c9a638b0be489b1677394a654f42a934c79"
FEEDBACK = RESULTS / "corrector_residual_feedback"
LEGACY = RESULTS / "corrector_spacetime_optimization"
VALIDATION = RESULTS / "corrector_spacetime_validation"
CONDITIONAL = RESULTS / "corrector_conditional_history"
ANCHORED = RESULTS / "corrector_anchored_history"
TRANSFER = RESULTS / "corrector_transfer_diagnosis"
PLANS = ("development_expansion.json", "period_plan.json", "later_plan.json")
TIME_STEP_RTOL = 1e-4


def history_key(row):
    return row["file"], row["start"]


def window_plan():
    manifest = read_json(FEEDBACK / "triplet_manifest.json")
    expansion = read_json(TRANSFER / "development_expansion.json")
    period = read_json(TRANSFER / "period_plan.json")
    later = read_json(TRANSFER / "later_plan.json")
    scopes = {role: entry["cases"] for role, entry in manifest.items()}
    scopes["development_extended"] = expansion["rows"]
    scopes["period"] = [dict(file=r["file"], re=r["re"], start=s) for r in period["chains"] for s in r["starts"]]
    scopes["period_extended"] = [dict(file=r["file"], re=r["re"], start=s) for r in later for s in r["starts"]]
    assert {role: len(rows) for role, rows in scopes.items()} == dict(
        train=822, development=24, test=24, development_extended=492, period=96, period_extended=168)
    keys = {role: set(map(history_key, rows)) for role, rows in scopes.items()}
    tracks = {role: {file for file, start in rows} for role, rows in keys.items()}
    assert all(len(keys[role]) == len(rows) for role, rows in scopes.items())
    assert len(tracks["train"]) == 46 and len(tracks["test"]) == len(tracks["development"]) == 12
    assert tracks["development"] == tracks["development_extended"]
    assert tracks["test"] == tracks["period"] == tracks["period_extended"]
    assert keys["development"] <= keys["development_extended"]
    assert keys["test"] <= keys["period"] and not keys["period"] & keys["period_extended"]
    assert not tracks["train"] & (tracks["development"] | tracks["test"])
    assert not tracks["development"] & tracks["test"]
    return scopes


def chronology(raw, scopes):
    by_file = defaultdict(list)
    for role, rows in scopes.items():
        for row in rows:
            by_file[row["file"]].append((role, row))
    manifest = {r["file"]: r for group in read_json(ROOT / "metadata/manifest.json")["files"].values() for r in group}
    audited = []
    for file, group in sorted(by_file.items()):
        with h5py.File(raw / file, "r") as handle:
            time = np.asarray(handle["t"]).reshape(-1).astype(np.float64)
            assert handle["u"].shape == handle["v"].shape and len(time) == handle["u"].shape[0]
        dts = np.diff(time)
        assert np.isfinite(time).all() and np.all(dts > 0)
        step = float(np.median(dts))
        for scope, row in group:
            s = row["start"]
            expected = dict(earlier=[s-20, s], history=[s, s+20], target=[s+20, s+40],
                            issue_frame=s+20, score_frame=s+40)
            assert row["re"] == manifest[file]["re"]
            assert all(key not in row or row[key] == value for key, value in expected.items())
            assert 20 <= s and s+40 <= len(time)
            local = dts[s-20:s+39]
            error = float(abs(local-step).max()) / step
            assert len(local) == 59 and error <= TIME_STEP_RTOL, (file, scope, s, step, error)
            audited.append(dict(scope=scope, file=file, re=row["re"], start=s, **expected,
                                boundary_frames=[s+18, s+19, s+20, s+21],
                                boundary_times=time[s+18:s+22].tolist(), nominal_dt=step, max_relative_dt_error=error))
    return audited


def register(raw):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    receipt = OUT / "REGISTRATION.json"
    if receipt.exists():
        assert all(sha(OUT / path) == digest for path, digest in read_json(receipt).items())
        return
    scopes = window_plan()
    archive_paths = [FEEDBACK / "artifact_audit.json", LEGACY / "artifact_audit.json",
                     VALIDATION / "artifact_audit.json", CONDITIONAL / "artifact_audit.json",
                     ANCHORED / "artifact_audit.json", TRANSFER / "artifact_audit.json"]
    inventory_path = RESULTS / "corrector_distribution_study" / "CONFIRMATION_INVENTORY.json"
    inventory = read_json(inventory_path)
    documented = {row["file"] for row in inventory["full_local_real_inventory"]}
    observed = {path.name for path in Path(raw).glob("*.h5")}
    assert documented == observed and not inventory["confirmation"]
    plan = dict(main=grid(), pressure=pressure_grid(), regimes=PRESSURE, seed=42, steps=CHECKPOINTS,
                layout="NCDHW", precision="FP32", width=32, batch=8, updates=6000, lr=.001, lr_end=1e-6,
                weight_decay=1e-5, clip=1, auxiliary_from=1000, min_development_step=1,
                budgets=dict(main_configurations=51, pressure_configurations=18, optional=8,
                             technical_recovery=3, absolute_new_projects=80),
                weights=dict(search="prior signed pure-MSE and single-loss checkpoints only", candidates=[.01, .1, 1.],
                             checkpoint=6000,
                             rule="Choose the positive value with smallest mean expanded-development MSE ratio to own MSE "
                                  "over CR-R and CR-RP per original term. Tie goes to lower weight. "
                                  "Discard an individual setting only for nonfinite gradients or established state/input mismatch."),
                freeze_order=["training-only true-boundary diagnostics", "weight selection from development and training gradients",
                              "complete main/pressure training and allowed development exploration", "freeze", "held scoring"])
    roles = dict(base=BASE, indexing="zero-based, half-open, issue_frame exclusive observed end, score_frame exclusive target end",
                 windows={name: len(rows) for name, rows in scopes.items()}, time_step_relative_tolerance=TIME_STEP_RTOL,
                 train_tracks=46, development_tracks=12, historical_tracks=12, independent_confirmations=[],
                 inventory_sha256=sha(inventory_path), pressures=PRESSURE,
                 archives={str(path.relative_to(ROOT)): sha(path) for path in archive_paths})
    hypotheses = dict(P1="joint original constraints vs own MSE", P2="each constraint removed from J4-in",
                      P3="boundary first difference", P4="two boundary second differences",
                      P5="both boundary terms vs J4-in", P6="all temporal terms vs only boundary",
                      P7="lead 1 and 2 with all 20 leads", P8="history input by boundary training interaction",
                      P9="previous reference-predicted residual value", P10="accuracy and cost vs frozen references",
                      P11="retrospective time and pressure transfer", P12="optional transmission or matching extensions")
    model = dict(branches=BRANCHES, input_slots=["observed", "observed_last_repeated", "current_native",
                                               "previous_true_residual", "previous_S3_residual", "previous_remaining"],
                 unused_slots="zero", output="complete current physical residual after multiplying by s_R",
                 inference=["read previous release", "read fully observed previous window", "issue current Native",
                            "predict residual once", "add residual once"], correction_strength=1,
                 uses_current_target=False, frozen_denoising=[99, 66, 33, 0],
                 initial_noise="all zeros", reference="OOF on training; complete frozen S3 on deployment; pressure isolation")
    loss = dict(interior_terms=TERMS, boundary_terms=BOUNDARY, magnitude_mask=False, directional_truth_threshold=.05,
                directional_prediction_norm_floor=.01, spatial_edges="unordered full 8-neighborhood",
                weights_add=dict(velocity="VEL-in + BV/19", acceleration="ACC-in + (BA1+BA2)/18"),
                weights_mean=dict(velocity="(19*VEL-in+BV)/20", acceleration="(18*ACC-in+BA1+BA2)/20"),
                history="detached last two physical previous true residual frames normalized by the training scale",
                internal_difference_counts=[19, 18], cross_difference_counts=[20, 20])
    contracts = dict(hypotheses=hypotheses, experiment_plan=plan, model_contract=model, loss_contract=loss,
                     data_roles=roles, boundary_loss_verification=verify_math())
    for name, entry in contracts.items():
        atomic_json(OUT / (name + ".json"), entry)
    atomic_json(OUT / "boundary_chronology.json", chronology(raw, scopes))
    for name in PLANS:
        copyfile(TRANSFER / name, OUT / name)
    names = ["PROTOCOL.md", "boundary_chronology.json", *PLANS, *(name + ".json" for name in contracts)]
    atomic_json(receipt, {name: sha(OUT / name) for name in names})
