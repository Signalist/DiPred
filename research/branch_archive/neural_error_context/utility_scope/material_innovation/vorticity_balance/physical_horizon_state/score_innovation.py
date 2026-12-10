"""Compare signed innovation transport to matched retraining and exact state removal."""

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import OUT as BASE, ROOT, save_receipt
from fit_innovation_state import OUT
from fit_measured_scope import STEPS
from innovation_state import MODES
from physical_scores import fit_scores
from score_components import checked
from score_horizon import interval_raw, reference_table

NAMES = {"native": "Native DiPred", "simple_refit": "SimpleRes", "fixed_motion": "Frozen direct",
         "joint_by_rate_lead": "Matched source joint fit", "integrate_signed": "Signed error differences",
         "parallel_signed": "Parallel signed differences", "integrate_misaligned": "Misaligned differences"}


def run():
    shard = BASE / "42"
    refs = reference_table()
    own = checked(OUT, "physical_leads.csv.gz")
    old = checked(shard, "physical_leads.csv.gz")
    raw = pd.concat((own, old, refs), ignore_index=True)
    keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    options = ("joint_by_rate_lead", "fixed_motion", "seed_only", "physical_seed", "index_seed",
               "frame_coefficients", "fitted_seed_persistence", "native", "simple_refit", "ordinary_ridge", "source_oof_simplex")
    pairs = [("integrate_signed", arm) for arm in (*MODES[1:], "integrate_reset", *options)]
    pairs.extend((mode, "joint_by_rate_lead") for mode in MODES[1:])
    result = fit_scores(raw, pairs, STEPS)
    dst = OUT / "score"
    dst.mkdir(exist_ok=True)
    result.to_csv(dst / "paired.csv", index=False)
    interval_raw(raw, pairs).to_csv(dst / "interval_paired.csv", index=False)
    focus = raw[raw.arm.isin(NAMES) & raw.checkpoint.isin((0, STEPS[-1]))]
    curves = []
    for (scope, rate), panel in focus.groupby(["scope", "rate"]):
        lead = panel.groupby(["file", "arm", "lead"]).mse.mean()
        by_lead = lead.groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert by_lead.index.tolist() == list(range(1, 21))
        render(by_lead, NAMES, dst / f"{scope}_{rate}")
        curves.append(by_lead.reset_index().assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(dst / "curves.csv", index=False)
    assert len(list(dst.glob("*.png"))) == 8 and all(Image.open(p).size == (1500, 600) for p in dst.glob("*.png"))

    d = checked(OUT, "state_components.csv")
    lp = raw[raw.arm.eq("integrate_signed") & raw.checkpoint.eq(480)]
    k = ["scope", "file", "boundary", "rate", "lead"]
    recovered = d.merge(lp, on=k, validate="one_to_one")
    l = recovered.base_mse - recovered["dot"] + recovered.energy
    parity = float((recovered.mse - l).abs().max())
    assert len(recovered) == len(d) == len(lp) and parity < 1e-8
    rs = d.assign(utility=d["dot"] - d.energy)
    means = rs.groupby(["scope", "rate", "file", "lead"])[["energy", "dot", "base_mse", "utility"]].mean()
    means.groupby(level=["scope", "rate", "lead"]).mean().reset_index().to_csv(dst / "state_energy.csv", index=False)
    save_receipt(dst, "receipt.json", code=sha_file(__file__), source=sha_file(OUT / "receipt.json"),
                 risk_parity=parity, new_native_denoises=0, new_confirmation_opened=0)
    selected = result.query("view=='full' and checkpoint==480 and rate==0 and arm=='integrate_signed' and metric in ['mse','dynamic']")
    print(selected[["scope", "metric", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
