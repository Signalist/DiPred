"""Score full physical horizons and explain the learned residual through sign and energy."""

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_edges import ARMS, BASE, BASELINES, OUT, ROOT, STEPS
from fit_horizon_state import save_receipt, verify
from physical_fields import KEYS
from physical_scores import fit_scores
from score_components import checked
from score_external import METRICS

SHOW = {"native": "Native DiPred", "simple_refit": "SimpleRes", "pure_history": "Strict history ensemble",
        "dipred_expert": "DiPred-conditioned expert", BASE: "Frozen source blend",
        "joint_latent": "Joint latent residual", "physical_control": "Physical stage control"}


def terms(output, measures, file_fields):
    group = [*file_fields, "file"]
    values = output.groupby(group)[measures].mean()
    return values.groupby(level=file_fields).mean().reset_index()


def signed_actions(base, out):
    detail = checked(base, "actions.csv.gz")
    cols = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
    np.testing.assert_allclose(detail.reference_mse - detail.twice_alignment + detail.action_energy,
                               detail.corrected_mse, rtol=3e-6, atol=2e-9)
    detail = detail.groupby(["scope", *KEYS, "arm"], as_index=False)[cols].mean()
    energy = detail.action_energy.clip(lower=1e-18)
    oracle = (detail.twice_alignment / (2 * energy)).clip(0, 4)
    detail["signed_gain"] = detail.reference_mse - detail.corrected_mse
    detail["scale_oracle_gain"] = oracle * detail.twice_alignment - oracle.pow(2) * energy
    detail["aligned_cosine"] = detail.twice_alignment / (2 * np.sqrt(detail.reference_mse * energy))
    detail.to_csv(out / "window_signed.csv", index=False)
    keys = ["scope", "arm"]
    a = terms(detail, [*cols, "signed_gain", "scale_oracle_gain"], keys)
    a["aligned_cosine"] = a.twice_alignment / (2 * np.sqrt(a.reference_mse * a.action_energy))
    a["signed_gain_pct"] = 100 * a.signed_gain / a.reference_mse
    a["scale_oracle_pct"] = 100 * a.scale_oracle_gain / a.reference_mse
    a.to_csv(out / "alignment.csv", index=False)
    source = checked(base, "source_scores.csv.gz")
    by_file = terms(source, ["mse", "twice_alignment", "energy"], ["medium", "arm", "checkpoint", "fold"])
    by_file = by_file.groupby(["medium", "arm", "checkpoint"], as_index=False)[
        ["mse", "twice_alignment", "energy"]].mean()
    r = by_file[by_file.arm.eq(BASE)].set_index("medium").mse
    by_file["reference_mse"] = by_file.medium.map(r)
    by_file["improvement_pct"] = 100 * (1 - by_file.mse / by_file.reference_mse)
    by_file["aligned_cosine"] = by_file.twice_alignment / (
        2 * np.sqrt(by_file.reference_mse * by_file.energy.clip(lower=1e-18)))
    by_file.to_csv(out / "training_risk.csv", index=False)


def run(seed):
    base = OUT / str(seed)
    r = verify(base)
    for folder, identity in r["fits"].items():
        model = verify(base / folder)
        assert model["seed"] == seed and model["updates"] == STEPS[-1]
        assert sha_file(base / folder / "receipt.json") == identity
        v = checked(base / folder, "train.csv")
        assert v.action_energy.iloc[0] == 0 and v.latent_grad.iloc[1] > 0 and v.support_key_grad.iloc[1] > 0
    assert len(r["fits"]) == 12 and r["new_native_denoises"] == 0 and r["new_confirmation_opened"] == 0
    roster = checked(base, "roster.csv.gz")
    train = roster[roster.split.eq("source")]
    held = roster[roster.split.eq("held")]
    assert train.groupby("fold").size().tolist() == [416, 392, 376]
    assert held.groupby("scope").size().tolist() == [64, 64]
    raw = checked(base, "physical_leads.csv.gz")
    axis = ["scope", *KEYS, "arm", "checkpoint"]
    assert not raw.duplicated([*axis, "lead"]).any() and raw.groupby(axis).lead.nunique().eq(20).all()
    comparisons = [(arm, ref) for arm in ARMS for ref in (BASE, "pure_history", "dipred_expert",
                                                        "frozen_inverse", *BASELINES)]
    comparisons.extend((ARMS[0], a) for a in ARMS[1:])
    score = fit_scores(raw, comparisons, STEPS)
    out = ROOT / f"score_{seed}"
    out.mkdir(exist_ok=True)
    score.to_csv(out / "paired.csv", index=False)
    terms(raw, list(METRICS), ["scope", "arm", "checkpoint"]).to_csv(out / "absolute.csv", index=False)
    signed_actions(base, out)
    upper = terms(checked(base, "capacity.csv.gz"),
                  ["reference_mse", "coarse_error", "projected_gain"], ["scope", "rate"])
    upper["coarse_capacity_pct"] = 100 * upper.projected_gain / upper.reference_mse
    upper.to_csv(out / "offline_capacity.csv", index=False)
    plot = raw[raw.arm.isin(SHOW) & raw.checkpoint.isin((0, STEPS[-1]))]
    series = []
    for (scope, rate), p in plot.groupby(["scope", "rate"]):
        m = p.groupby(["arm", "lead", "file"]).mse.mean().groupby(level=[0, 1]).mean().unstack("arm")
        assert m.index.tolist() == list(range(1, 21))
        render(m, SHOW, out / f"{scope}_{rate}")
        series.append(m.reset_index().assign(scope=scope, rate=rate))
    pd.concat(series, ignore_index=True).to_csv(out / "curves.csv", index=False)
    images = list(out.glob("*.png"))
    assert len(images) == 8 and all(Image.open(f).size == (1500, 600) for f in images)
    save_receipt(out, "receipt.json", code=sha_file(__file__), fit=sha_file(base / "receipt.json"),
                 seed=seed, new_native_denoises=0, new_confirmation_opened=0)
    display = score.query('view=="full" and metric=="mse" and rate==0 and checkpoint==240')
    display = display[display.reference.isin((BASE, "physical_control", "terminal_control", "motion_control"))]
    print(display[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    run(p.parse_args().seed)
