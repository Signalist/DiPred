"""Pair conditional-risk predictions on matched original files and all 20 leads."""

import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_joint_risk import ARMS, DUAL_RUN, ROOT, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import previous
from score_medium import METRICS, phases
from score_window import assert_common

LABELS = dict(joint_signed="Signed conditional moments", joint_motion="Matched observed motion",
              joint_empty="No observed error", point="Matched full-window MSE",
              expert_loss="Feature-based expert-risk fit", source_inverse="Source inverse MSE",
              source_lead_blend="Fixed source lead blend", zero_covariance_at_issue="Conditional covariance removed",
              native_neural="Native neural expert", history_neural="History neural expert")
NAMES.update(LABELS)


def check_prior(raw, old):
    keys = ["scope", "file", "rate", "boundary", "lead", "arm"]
    p = old[old.arm.isin(("native", "native_neural", "history_neural", "average", "source_lead_blend"))]
    x = raw[raw.arm.isin(p.arm.unique())].groupby(keys).mse.mean().sort_index()
    y = p.set_index(keys).mse.sort_index()
    pd.testing.assert_index_equal(x.index, y.index)
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=3e-5)


def summaries(folders, out):
    raw = pd.concat([checked(p, "moment_leads.csv.gz") for p in folders], ignore_index=True)
    dims = ["scope", "rate", "file", "arm", "lead", "seed"]
    metrics = ["moment", "true_moment", "product", "true_product", "squared_moment_error", "static_moment_error",
               "squared_product_error", "static_product_error", "weight", "initial_weight", "risk_reduction"]
    files = raw.groupby(dims)[metrics].mean().groupby(level=[0, 1, 2, 3, 4]).mean().reset_index()
    files.to_csv(out / "moments_by_file.csv", index=False)
    per_lead = files.groupby(["scope", "rate", "arm", "lead"])[metrics].mean()
    per_lead.to_csv(out / "moments_by_lead.csv")
    summary = files.groupby(["scope", "rate", "file", "arm"])[metrics].mean().groupby(level=[0, 1, 3]).mean()
    summary = summary.assign(moment_skill_pct=100*(1-summary.squared_moment_error/summary.static_moment_error),
                             alignment_skill_pct=100*(1-summary.squared_product_error/summary.static_product_error))
    summary.to_csv(out / "moments_summary.csv")
    u = pd.concat([checked(p, "signed_utility.csv.gz") for p in folders], ignore_index=True)
    dims = ["scope", "rate", "region", "arm"]
    u.groupby(dims + ["file", "seed"])[["reference_mse", "twice_alignment", "energy", "updated_mse"]].mean().groupby(
        level=[0, 1, 2, 3, 4]).mean().groupby(level=[0, 1, 2, 3]).mean().to_csv(out / "signed_utility.csv")


def run(seeds, budget):
    folders = [ROOT / "fits" / f"{n}_{budget}" for n in seeds]
    current = pd.concat([checked(p, "physical_leads.csv.gz") for p in folders], ignore_index=True)
    old, sources = previous("measured", 42)
    geometry = checked(DUAL_RUN, "physical_leads.csv.gz")
    check_prior(current, geometry)
    q = geometry.query("checkpoint==960 and arm in ['signed_mix','motion_mix','free_vector']").assign(checkpoint=0)
    data = pd.concat((current, old, q), ignore_index=True)
    assert_common(data)
    out = ROOT / "score" / f"{'_'.join(map(str, seeds))}_{budget}"
    out.mkdir(exist_ok=True, parents=True)
    steps = [i for i in STEPS if i <= budget]
    refs = {"native", "source_lead_blend", "source_inverse", "average", "native_neural", "history_neural",
            "simple_refit", "old_signed_pair", "previous_structured", "empirical_replayed", "published_combination",
            "published_fforma6", "signed_mix", "free_vector"}
    pairs = [("joint_signed", k) for k in sorted(refs & set(data.arm))]
    pairs.extend(("joint_signed", k) for k in (*ARMS[1:], "zero_covariance_at_issue"))
    pairs.extend((k, "source_lead_blend") for k in ARMS[1:])
    pairs.extend((k, "source_lead_blend") for k in ("source_inverse", "zero_covariance_at_issue", "average"))
    stats = fit_scores(data, pairs, steps)
    stats.to_csv(out / "paired.csv", index=False)
    if len(seeds) > 1:
        for seed in seeds:
            subset = data[data.seed.eq(seed) | data.checkpoint.eq(0)]
            fit_scores(subset, pairs, [budget]).to_csv(out / f"seed_{seed}.csv", index=False)
    phases(data).to_csv(out / "file_scores.csv", index=False)
    dims = ["scope", "rate", "arm", "checkpoint"]
    data.groupby(dims + ["file", "seed"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3, 4]).mean().groupby(
        level=[0, 1, 2, 3]).mean().to_csv(out / "absolute_scores.csv")
    listed = pd.concat([checked(p, "oracle_leads.csv.gz") for p in folders], ignore_index=True)
    diag = pd.concat((listed, current[current.arm.eq("source_lead_blend")]), ignore_index=True)
    assert_common(diag)
    tests = [(k, "source_lead_blend") for k in sorted(set(listed.arm))]
    fit_scores(diag, tests, [0]).to_csv(out / "descriptive_bounds.csv", index=False)
    summaries(folders, out)
    curves(data, out, budget, {"native", "simple_refit", "source_lead_blend", "source_inverse", "joint_signed",
                              "joint_empty", "point", "expert_loss"})
    save_receipt(out, "receipt.json", code=sha_file(__file__), directories={
        str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in (*sources, DUAL_RUN, *folders)
    }, new_native_denoises=0, new_confirmation_opened=0)
    test = stats.query("rate==0 and view=='full' and metric=='mse' and checkpoint==@budget")
    print(test.query("scope=='measured_original'")[["arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", nargs="+", choices=(42, 7, 109), type=int, default=[42])
    cli.add_argument("--steps", choices=STEPS, type=int, default=960)
    o = cli.parse_args()
    run(o.seed, o.steps)
