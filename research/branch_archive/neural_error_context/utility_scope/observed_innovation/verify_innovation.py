"""Verify the matched study, causality evidence and state-only risk decomposition."""

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from fit_innovation import HERE, SCREEN
from innovation_model import ANCHORS, MODES
from kinematics_data import digest
from score_directions import IDS


def read(file):
    return json.loads(file.read_text())


def verify_models(root, control):
    r = read(root / "scores.json")
    assert r["code"] == digest(HERE / "score_innovation.py")
    assert r["new_native_calls"] == 0 and r["future_rows"] == 89280 and r["observation_rows"] == 42408
    signatures, params = set(), set()
    for mode in MODES:
        path = root / "42" / f"{mode}.pt"
        model = read(path.with_suffix(".json"))
        assert model["weight"] == digest(path) == r["weights"][f"42_{mode}"]
        assert model["updates"] == 900 and model["windows"] == 2199
        assert model["draw_count"]["source"] == 2700 and sum(model["draw_count"].values()) == 5400
        assert model["new_native_calls"] == 0 and not model["valid_used_for_selection"]
        assert model.get("persistent_observation", False) == (root.name == "persistent")
        assert model["draw_hash"] == control["sampled_draws_sha"]
        signatures.add(model["draw_hash"])
        params.add(model["trainable"])
        train = pd.read_csv(path.with_name(f"{mode}_training.csv"))
        assert len(train) == 900 and train.correction_energy.iloc[0] == 0
        assert train.correction_energy.iloc[1] > 0 and train.shared_transition_gradient.iloc[1:6].max() > 0
    assert len(signatures) == len(params) == 1


def verify_forecasts(root):
    trace = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
    k = IDS + ["anchor", "seed", "lead"]
    assert len(trace) == 89280 and set(trace.anchor) == set(ANCHORS)
    assert not trace.duplicated(k + ["arm"]).any()
    g = trace.groupby(IDS + ["anchor", "seed", "arm"]).lead
    assert g.size().eq(20).all() and g.min().eq(1).all() and g.max().eq(20).all()
    z = trace[trace.arm.eq("signed")].merge(trace[trace.arm.eq("signed_reset")][k+["mse"]],
                                          on=k, validate="one_to_one", suffixes=("", "_reset"))
    rule = z.mse - z.mse_reset - z.state_delta_mse + 2 * z.state_delta_dot
    assert rule.abs().max() < 1e-7
    assert z.state_delta_mse.gt(0).any()

    obs = pd.read_csv(root / "observed_leads.csv.gz", low_memory=False)
    assert len(obs) == 42408 and not obs.duplicated(IDS + ["seed", "step", "arm"]).any()
    calls = obs.groupby(IDS + ["seed", "arm"]).step
    assert calls.min().eq(2).all() and calls.max().eq(20).all() and calls.size().eq(19).all()
    assert obs.auxiliary_mse.ge(0).all() and obs.innovation_motion_cosine.abs().max() <= 1.00001
    for p in root.glob("*.png"):
        with Image.open(p) as im:
            assert im.width * 2 == im.height * 5
    assert len(list(root.glob("*.png"))) == 12


def audit(root):
    file = (HERE if root.resolve() == SCREEN else root) / "issue_audit.csv"
    steps = pd.read_csv(file)
    note = read(file.with_suffix(".json"))
    assert len(steps) == 4 and steps.windows.sum() == 24
    assert steps.denoises.eq(4).all() and steps.relative_mse_drift.max() < .004
    assert note["observe_predicts_each_x_before_assimilation"]
    assert note["issued_prefix_causal_in_physical_lead"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    a = p.parse_args()
    control = read(HERE.parent / "local_complementarity/balanced/42/local_dynamic.json")
    verify_models(a.output, control)
    verify_forecasts(a.output)
    audit(a.output)
    print("Verified fixed draws, observed and future physical leads, causal issue and state-only energy.")
