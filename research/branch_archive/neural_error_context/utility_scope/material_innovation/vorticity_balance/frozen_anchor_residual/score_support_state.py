"""Score identical held windows, including the stronger strict-history ensemble."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt, verify
from fit_support_state import ARMS, BASE, OUT, ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_external import METRICS

DISPLAY = {
    "native": "Native DiPred",
    "simple_refit": "SimpleRes",
    "frozen_inverse": "Frozen inverse error",
    "pure_history": "Strict history ensemble",
    BASE: "Fixed DiPred-conditioned reference",
    "signed_state": "Signed support state",
    "matched_motion": "Equal-energy motion",
}


def aggregate(trace, budget):
    keys = ["scope", "anchor", "space", "arm", "lead_block", "view"]
    window = ["file", "boundary", "rate", "fold"]
    metrics = ["signed_gain", "bounded_oracle", "twice_alignment", "energy"]
    energy = trace.groupby([*keys, *window])[metrics].sum()
    mse = trace.groupby([*keys, *window]).reference_mse.first()
    file = energy.join(mse).groupby(level=[*keys, "file"]).mean()
    values = file.groupby(level=keys).mean().reset_index()
    for stat in metrics:
        values[f"{stat}_pct"] = 100 * values[stat] / values.reference_mse
    keys = ["scope", "anchor", "lead_block", "view"]
    energy = budget.groupby([*keys, *window]).band_outside_mse.sum()
    mse = budget.groupby([*keys, *window]).reference_mse.first()
    file = energy.to_frame().join(mse).groupby(level=[*keys, "file"]).mean()
    remaining = file.groupby(level=keys).mean().reset_index()
    remaining["residual_outside_pct"] = 100 * remaining.band_outside_mse / remaining.reference_mse
    return values, remaining


def run():
    node = OUT / "42"
    receipt = verify(node)
    assert receipt["updates"] == 3 * len(ARMS) * STEPS[-1] and receipt["new_native_denoises"] == 0
    for location, digest in receipt["fits"].items():
        fit = verify(node / location)
        assert sha_file(node / location / "receipt.json") == digest and fit["updates"] == STEPS[-1]
        trace = checked(node / location, "train.csv")
        assert trace.energy.iloc[0] == 0 and trace[["key_grad", "query_grad", "value_grad"]].iloc[1].min() > 0
    raw = checked(node, "physical_leads.csv.gz")
    refs = [BASE, "pure_history", "frozen_inverse", "native", "simple_refit", "strong_direct", "empirical"]
    pairs = [(arm, ref) for arm in ARMS for ref in refs] + [(ARMS[0], ARMS[1]), (BASE, "pure_history")]
    scores = fit_scores(raw, pairs, STEPS)
    out = ROOT / "state_score"
    out.mkdir(exist_ok=True)
    scores.to_csv(out / "paired.csv", index=False)
    key = ["scope", "arm", "checkpoint"]
    a = raw.groupby([*key, "file"])[list(METRICS)].mean().groupby(level=key).mean().reset_index()
    a.to_csv(out / "absolute.csv", index=False)
    additions = checked(node, "signed_leads.csv.gz")
    cols = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    np.testing.assert_allclose(additions.reference_mse - additions.twice_alignment + additions.action_energy,
                               additions.corrected_mse, rtol=3e-6, atol=2e-9)
    actions = additions.groupby(["scope", "arm", "file"])[cols].mean().groupby(level=[0, 1]).mean()
    actions["cosine"] = actions.twice_alignment / (2 * np.sqrt(actions.reference_mse * actions.action_energy))
    actions.to_csv(out / "action_summary.csv")

    audit = ROOT / "direction_audit"
    direction, remaining = aggregate(checked(audit, "signed_blocks.csv.gz"), checked(audit, "remaining_budget.csv.gz"))
    direction.to_csv(out / "direction_by_file.csv", index=False)
    remaining.to_csv(out / "remaining_by_file.csv", index=False)

    curves = []
    for (scope, cadence), data in raw[raw.checkpoint.isin((0, STEPS[-1]))].groupby(["scope", "rate"]):
        t = data[data.arm.isin(DISPLAY)].groupby(["arm", "lead", "file"]).mse.mean()
        t = t.groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert t.index.tolist() == list(range(1, 21))
        render(t, DISPLAY, out / f"{scope}_{cadence}")
        curves.append(t.reset_index().assign(scope=scope, rate=cadence))
    pd.concat(curves, ignore_index=True).to_csv(out / "curves.csv", index=False)
    figures = list(out.glob("*.png"))
    assert len(figures) == 8 and all(Image.open(f).size == (1500, 600) for f in figures)
    save_receipt(out, "receipt.json", code=sha_file(__file__), fits=sha_file(node / "receipt.json"),
                 direction=sha_file(audit / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    metrics = scores.query('view == "full" and metric == "mse" and rate == 0 and checkpoint == 240')
    print(metrics[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
