"""Verify saved source cohorts, readout identities, and physical scores."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from kinematics_data import digest
from score_directions import IDS, PRIOR
from vorticity_condition import ARMS, HERE, feature_identity


def verify(root):
    plots = 0
    for scope, expected in (("all", (2199, 372)), ("cylinder_high", (2087, 356))):
        folder = root / f"{scope}_42"
        receipt = json.loads((folder / "scores.json").read_text())
        assert receipt["native_calls"] == 0 and receipt["prior_refs"] == digest(PRIOR)
        assert receipt["scorer"] == digest(HERE / "score_vorticity.py")
        for role, identity in receipt["sources"].items():
            assert identity == feature_identity(role)
        basis = HERE.parent / "physical_clock" / f"phase_{scope}_42" / "physical_leads.csv.gz"
        assert receipt["prior_phase"] == digest(basis)
        sampler = set()
        for arm in ARMS:
            path = folder / f"{arm}.pt"
            note = json.loads(path.with_suffix(".json").read_text())
            assert digest(path) == receipt["weights"][arm] == note["weights"]
            assert note["fitter"] == digest(HERE / "fit_vorticity.py")
            assert (note["training_windows"], note["validation_windows"]) == expected
            assert note["updates"] == 600
            sampler.add(note["sampler"])
            logs = pd.read_csv(folder / f"{arm}_training.csv")
            assert len(logs) == 601 and logs.coefficient.iloc[0] == 0
            assert logs.body_grad.iloc[1:6].max() > 0
        assert len(sampler) == 1
        raw = pd.read_csv(folder / "physical_leads.csv.gz", low_memory=False)
        assert len(raw) == receipt["rows"] == 44640
        keys = IDS + ["seed", "arm"]
        assert raw.lead.between(1, 20).all() and not raw.duplicated(keys + ["lead"]).any()
        assert raw.groupby(keys).lead.nunique().eq(20).all()
        window = raw.groupby(keys, as_index=False)[["mse", "dynamic", "mean_field", "dot", "energy"]].mean()
        np.testing.assert_allclose(window.mse, window.dynamic + window.mean_field, atol=1e-9, rtol=1e-5)
        start = window[window.arm.eq("frozen_center")][IDS + ["seed", "mse"]]
        pair = window.merge(start, on=IDS + ["seed"], validate="many_to_one", suffixes=("", "_center"))
        np.testing.assert_allclose(pair.mse_center - pair.mse, 2 * pair["dot"] - pair.energy,
                                   atol=2e-8, rtol=1e-4)
        if scope != "all":
            indicators = pd.read_csv(folder / "paired.csv")
            numbers = indicators[indicators.cohort.isin(("held_rate1", "held_rate2"))]
            assert not numbers.empty and numbers.trajectories.eq(2).all()
        for png in folder.glob("*.png"):
            with Image.open(png) as plot:
                assert plot.width * 2 == plot.height * 5
            plots += 1
    assert plots == 10
    diagnostic = pd.read_csv(HERE / "held_utility_windows.csv")
    assert len(diagnostic) == 48 and diagnostic.file.nunique() == 2
    assert diagnostic.groupby(["rate", "segment"]).size().eq(8).all()
    assert (diagnostic.knot_oracle <= diagnostic.bounded_knot_oracle + 1e-9).all()
    assert (diagnostic.bounded_knot_oracle <= diagnostic.frozen + 1e-9).all()
    receipt = json.loads((HERE / "held_utility_identity.json").read_text())
    assert receipt["truth_diagnostic_only"] and receipt["native_calls"] == 0
    assert receipt["code"] == digest(HERE / "diagnose_high_band.py")
    assert receipt["source"] == feature_identity("sim_validation")
    assert receipt["weight"] == digest(root / "cylinder_high_42" / "paired_phase.pt")
    live = pd.read_csv(HERE / "issue_audit.csv")
    assert live.denoises.eq(4).all() and live.windows.eq(8).all()
    assert live.max_difference.lt(.001).all() and live.risk_drift.lt(.004).all()
    print("Verified ten 600-update readouts, 89,280 physical scores, 48 diagnostic rows, "
          "ten figures and a real single-window issue.")


if __name__ == "__main__":
    verify(HERE / "screen")
