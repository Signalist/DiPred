"""Pair complete two-forecast predictions against prior learned and empirical references."""

import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_forecast_stress import ROOT as STRESS
from fit_horizon_state import save_receipt
from fit_two_forecasts import ROOT, ARMS, STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_forecast_stress import OLD, previous
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(native_neural="Native-informed 960-step point", history_neural="Pure-history 960-step point",
             average="Equal neural forecast blend", source_lead_blend="Source-fitted lead blend",
             signed_mix="Local blend and orthogonal residual", motion_mix="Observed-motion control",
             free_vector="Same-capacity free-vector output", shifted="Spatial stress control")


def run(seeds, budget):
    folders = [ROOT / f"{seed}_{budget}" for seed in seeds]
    old = previous("measured", 42)
    stress = STRESS / "fits" / "measured_42_960"
    external = checked(stress, "leads_real.csv.gz")
    external = external[external.checkpoint.eq(960) & external.arm.isin(("matched", "shifted"))].assign(checkpoint=0)
    sources = [*folders, *old[1], stress]
    result = pd.concat([checked(folder, "physical_leads.csv.gz") for folder in folders], ignore_index=True)
    data = pd.concat((result, old[0], external), ignore_index=True)
    assert_common(data)
    methods = ("native_neural", "history_neural", "average", "source_lead_blend", "native",
               *OLD, "old_signed_pair", "previous_structured", "matched", "shifted")
    pairs = ([(arm, ref) for arm in ARMS for ref in methods if ref in set(data.arm)] +
             [("signed_mix", "motion_mix"), ("signed_mix", "free_vector"), ("motion_mix", "free_vector"),
              ("source_lead_blend", "native_neural"), ("source_lead_blend", "history_neural"),
              ("native_neural", "history_neural")])
    points = [step for step in STEPS if step <= budget]
    out = ROOT / "score" / f"{'_'.join(map(str, seeds))}_{budget}"
    out.mkdir(exist_ok=True, parents=True)
    table = fit_scores(data, pairs, points)
    table.to_csv(out / "paired.csv", index=False)
    if len(seeds) > 1:
        for seed in seeds:
            fit_scores(data[data.seed.eq(seed) | data.checkpoint.eq(0)], pairs, [budget]).to_csv(
                out / f"seed_{seed}.csv", index=False
            )
    phases(data).to_csv(out / "file_scores.csv", index=False)
    idx = ["scope", "arm", "checkpoint", "rate"]
    data.groupby(idx + ["seed", "file"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3]).mean().to_csv(
        out / "absolute_scores.csv"
    )
    terms = pd.concat([checked(folder, "signed_utility.csv.gz") for folder in folders], ignore_index=True)
    terms.groupby(["scope", "arm", "variant", "region", "rate", "file"])[
        ["reference_mse", "twice_alignment", "energy", "updated_mse"]
    ].mean().groupby(level=[0, 1, 2, 3, 4]).mean().to_csv(out / "utility.csv")
    details = result[result.arm.isin(("native_neural", "history_neural")) & result.checkpoint.eq(0)]
    oracle = details.groupby(["scope", "rate", "file", "group", "boundary", "seed", "arm"]).mse.mean().unstack()
    oracle = oracle.assign(best_window=oracle.min(axis=1), native_wins=oracle.native_neural < oracle.history_neural)
    oracle.groupby(level=["scope", "rate", "file"]).mean().groupby(level=["scope", "rate"]).mean().to_csv(
        out / "descriptive_oracle.csv"
    )
    curves(data, out, budget, {"native", "simple_refit", "native_neural", "history_neural",
                              "source_lead_blend", "signed_mix", "free_vector"})
    save_receipt(out, "receipt.json", code=sha_file(__file__),
                 sources={str(p.relative_to(ROOT.parent.parent)): sha_file(p / "receipt.json") for p in sources},
                 steps=points, new_native_denoises=0, new_confirmation_opened=0)
    v = table.query("scope=='measured_original' and rate==0 and metric=='mse' and view=='full' and checkpoint==@budget")
    print(v[v.arm.eq("signed_mix")][["reference", "effect_pct", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 7, 109), default=[42])
    cli.add_argument("--steps", choices=STEPS, type=int, default=960)
    a = cli.parse_args()
    run(a.seeds, a.steps)
