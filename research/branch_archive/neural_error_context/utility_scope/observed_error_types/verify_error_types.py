"""Check weights, matched draws, causal replay and physical results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from error_type_model import ARMS, PRETRAINED
from fit_error_types import HERE, SCREEN
from kinematics_data import digest
from score_directions import IDS


def read(path):
    return json.loads(path.read_text())


def receipt(root, scores):
    seed = scores["seed"]
    floor = root / str(seed)
    declared_hash = digest(HERE / "error_type_model.py")
    for names, code, steps in (([f"encoder_{m}" for m in PRETRAINED], "encoder_weights", 600),
                               (ARMS, "trained_weights", 750)):
        declarations = set()
        for name in names:
            weight = floor / f"{name}.pt"
            meta = read(weight.with_suffix(".json"))
            assert meta["model"] == declared_hash and meta["code"] == digest(HERE / "fit_error_types.py")
            assert digest(weight) == scores[code][meta["arm"]] == meta["weight"]
            assert meta["updates"] == steps and meta["fit_windows"] == 2199 and not meta["held_for_selection"]
            assert sum(meta["draw_counts"].values()) == steps*6 and meta["draw_counts"]["source"] == steps*3
            declarations.add((meta["draw_hash"], meta["scale"], meta["trainable"]))
            train = pd.read_csv(floor / f"{name}_training.csv")
            assert len(train) == steps and train.correction_energy.iloc[0] == 0
            assert train.correction_energy.iloc[1] > 0 and np.isfinite(train.to_numpy()).all()
            key = "image_gradient" if code == "encoder_weights" else "field_gradient"
            assert train[key].iloc[1:6].max() > 0
            if code == "trained_weights":
                assert meta["observer_weight"] == scores["encoder_weights"][meta["observer"]]
        assert len(declarations) == 1


def risk(root):
    k = [*IDS, "seed", "anchor"]
    rows = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
    assert len(rows) == 74400 and not rows.duplicated(k + ["arm", "lead"]).any()
    assert rows.groupby(k + ["arm"]).lead.agg(["size", "min", "max"]).eq([20,1,20]).all().all()
    assert rows.groupby(["role", "domain", "file"]).ngroups == 63
    file = rows.groupby(k + ["arm"])[["mse", "dot", "energy", "mean_field", "dynamic"]].mean().reset_index()
    base = file[file.arm.eq("fixed")][k + ["mse"]].rename(columns={"mse":"fixed"})
    joined = file.merge(base, on=k, validate="many_to_one")
    delta = joined.mse - joined.fixed + 2*joined["dot"] - joined.energy
    assert delta.abs().max() < 1e-7
    assert (file.mse-file.mean_field-file.dynamic).abs().max() < 1e-7
    observed = pd.read_csv(root / "observed_leads.csv.gz", low_memory=False)
    assert len(observed) == 40176 and not observed.duplicated(IDS + ["task", "arm", "observed_step"]).any()
    assert observed.groupby(IDS + ["task","arm"]).observed_step.agg(["size","min","max"]).eq([12,9,20]).all().all()
    assert len(list(root.glob("*.png"))) == 12
    for fig in root.glob("*.png"):
        with Image.open(fig) as image:
            assert image.width * 2 == image.height * 5


def diagnostics(root):
    a = pd.read_csv(root / "issue_audit.csv")
    assert len(a) == 4 and a.windows.sum() == 24 and a.denoises.eq(4).all()
    assert a.relative_covariance_drift.max() < 1e-5 and a.relative_mse_drift.max() < .004
    online = read(root / "issue_audit.json")
    assert online["code"] == digest(HERE / "audit_error_types.py")
    assert online["truth_not_deployment_input"] and not online["independent_confirmation_used"]
    oracle = pd.read_csv(root / "oracle_windows.csv.gz")
    assert len(oracle) == 4464 and (oracle.mse - oracle.fixed_mse).max() < 1e-8
    estimate = pd.read_csv(root / "estimability_windows.csv.gz")
    assert len(estimate) == 3720
    check = estimate.mse - estimate.fixed_mse + 2 * estimate.alignment - estimate.energy
    assert check.abs().max() < 1e-8
    e = read(root / "estimability_receipt.json")
    assert e["training_windows"] == 2199 and e["development_windows"] == 372
    assert e["code"] == digest(HERE / "probe_axis_estimability.py") and e["backbone_calls"] == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    a = p.parse_args()
    scores = read(a.output / "scores.json")
    assert scores["code"] == digest(HERE / "score_error_types.py") and scores["new_native_calls"] == 0
    receipt(a.output, scores)
    risk(a.output)
    diagnostics(a.output)
    print("Verified fitted coordinates, paired physical risk, oracle and estimability diagnostics, and live issue.")
