"""Summarize forecast stress experiments with matched source and original-file pairing."""

import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_forecast_stress import ROOT, ARMS, STEPS, VIEWS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import old
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(native="Native DiPred", frozen_direct="Fixed 960-step direct", clean="Same-capacity clean fit",
             matched="Paired-clock fit", shifted="Spatial placebo", motion="Observed-motion control",
             no_native_query="No explicit Native re-fit", strict_history="Frozen history",
             matched_query_replaced="Native query replaced")
OLD = ("simple_refit", "empirical_replayed", "measured_clock_reference", "published_combination",
       "published_strict_history", "strong_fixed", "ordinary_ridge", "published_fforma6")
KEY = ["scope", "file", "group", "boundary", "rate", "seed"]


def strata(derived, label, out, budget):
    arms = ["native", "strict_history", "frozen_direct", "clean", "matched", "shifted",
            "motion", "no_native_query", "matched_query_replaced"]
    components = (derived[derived.arm.isin(arms) & derived.checkpoint.isin((0, budget))]
                  .groupby(KEY + ["arm"]).mse.mean().unstack("arm").reset_index())
    for name in ("native", "strict_history", "frozen_direct"):
        np.testing.assert_allclose(components[name], components[KEY].merge(
            label, on=KEY, how="left", validate="one_to_one"
        )[{"native": "native_mse", "strict_history": "history_mse", "frozen_direct": "real_direct_mse"}[name]],
            atol=1e-7, rtol=3e-5)
    sets = {"native": "strict_history", "frozen_direct": "strict_history"}
    rows = []
    for builder, reference in sets.items():
        frame = components.assign(advantage=components[builder].lt(components[reference]))
        for (scope, rate, advantage), group in frame.groupby(["scope", "rate", "advantage"]):
            per_file = group.groupby("file")[arms].mean()
            effect = dict((k, 100 * (1 - a / per_file.clean.mean())) for k, a in per_file.mean().items())
            rows.append(dict(scope=scope, rate=rate, more_accurate=advantage, stratum_comparison=builder,
                             reference=reference, files=len(per_file), windows=len(group),
                             groups=group.group.nunique(), **effect))
    pd.DataFrame(rows).to_csv(out / "natural_strata.csv", index=False)


def joint_pairs(view, current, refs):
    baseline = ("frozen_direct", "strict_history", "clean", "shifted", "motion",
                "no_native_query", "matched_query_replaced")
    p = [("matched", q) for q in baseline]
    p.extend((q, "frozen_direct") for q in ARMS if q != "matched")
    if view == "real":
        p.extend((a, b) for a in ("matched", "clean") for b in ("native", *OLD, "previous_structured",
                                                                "history_only_retrained", "old_signed_pair"))
    return [pair for pair in p if set(pair) <= (current | refs)]


def reduction_under_stress(sets, out, budget):
    methods = ["frozen_direct", "clean", "matched", "shifted", "motion", "no_native_query"]
    rows = []
    for key, data in sets.items():
        chosen = data[data.checkpoint.isin((0, budget)) & data.arm.isin(methods)]
        f = chosen.groupby(KEY + ["arm"], as_index=False).mse.mean()
        f = f.groupby(["scope", "rate", "group", "file", "seed", "arm"]).mse.mean()
        rows.append(f.rename(key))
    result = pd.concat(rows, axis=1)
    assert result.notna().all().all()
    result["swap_increase"] = result.clock_swap - result.real
    result["phase_increase"] = result.phase_shift - result.real
    result.to_csv(out / "stress_per_file.csv")
    summary = result.groupby(["scope", "rate", "file", "arm"]).mean().groupby(["scope", "rate", "arm"]).mean()
    summary.to_csv(out / "stress_absolute.csv")


def previous(role, seed):
    ref, source = old()
    sub = ref[ref.arm.isin(OLD)]
    fits = ROOT.parent / "cross_original_analogue" / "fits" / f"{role}_42"
    aligned = checked(fits, "physical_leads.csv.gz").query("checkpoint==960 and arm=='pair_aligned'")
    aligned = aligned.assign(checkpoint=0, arm="old_signed_pair")
    source.append(fits)
    if role == "measured":
        zero = ROOT.parent / "cross_original_analogue" / "strict_zero_native"
        q = checked(zero, "physical_leads.csv.gz")
        z = q.query("arm=='zero_pair_mse' and checkpoint==960").assign(
            checkpoint=0, arm="history_only_retrained"
        )
        assert not z.empty
        sdir = ROOT.parent / "matched_native_subspace" / "structured" / f"measured_{seed}"
        structured = checked(sdir, "physical_leads.csv.gz").query("arm=='structured' and checkpoint==960")
        structured = structured.assign(checkpoint=0, arm="previous_structured")
        sub = pd.concat((sub, z, structured), ignore_index=True)
        source.extend((zero, sdir))
    return pd.concat((sub, aligned), ignore_index=True), source


def run(role, seeds, budget):
    roots = [ROOT / "fits" / f"{role}_{s}_{budget}" for s in seeds]
    out = ROOT / "score" / f"{role}_{'_'.join(map(str, seeds))}_{budget}"
    out.mkdir(exist_ok=True, parents=True)
    sets, all_ = {}, []
    archives = [previous(role, k) for k in seeds]
    refs = pd.concat([data for data, _ in archives], ignore_index=True).drop_duplicates()
    sources = set(p for _, sources in archives for p in sources)
    labels = pd.concat([checked(p, "native_strata.csv") for p in roots], ignore_index=True)
    for view in VIEWS:
        data = pd.concat([checked(p, f"leads_{view}.csv.gz") for p in roots], ignore_index=True)
        sets[view] = data
        roster = set(data.arm)
        if view == "real":
            strata(data, labels, out, budget)
            data = pd.concat((data, refs), ignore_index=True)
        assert_common(data)
        steps = [s for s in STEPS if s <= budget]
        pairs = joint_pairs(view, roster, set(data.arm))
        both = fit_scores(data, pairs, steps).assign(scenario=view)
        all_.append(both)
        phases(data).to_csv(out / f"file_scores_{view}.csv", index=False)
        key = ["scope", "arm", "checkpoint", "rate"]
        data.groupby(key + ["seed", "file"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3, 4]).mean().to_csv(
            out / f"seed_absolute_{view}.csv"
        )
        if view == "real":
            curves(data, out, budget, {"native", "simple_refit", "frozen_direct", "clean", "matched", "strict_history"})
            if len(seeds) > 1:
                for s in seeds:
                    fit_scores(data[data.seed.eq(s) | data.checkpoint.eq(0)], pairs, [budget]).to_csv(
                        out / f"real_seed_{s}.csv", index=False
                    )
    table = pd.concat(all_, ignore_index=True)
    table.to_csv(out / "paired.csv", index=False)
    reduction_under_stress(sets, out, budget)
    terms = pd.concat([checked(p, "signed_utility.csv.gz") for p in roots], ignore_index=True)
    keys = ["scope", "variant", "arm", "region", "rate"]
    metrics = ["reference_mse", "twice_alignment", "energy", "updated_mse"]
    terms.groupby(keys + ["file"])[metrics].mean().groupby(level=keys).mean().to_csv(out / "signed_utility.csv")
    save_receipt(out, "receipt.json", code=sha_file(__file__), source={
        str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json") for p in {*roots, *sources}},
        steps=steps, new_native_denoises=0, new_confirmation_opened=0)
    view = table.query("scope=='measured_original' and view=='full' and rate==0 and metric=='mse' and checkpoint==@budget")
    print(view[view.arm.eq("matched")][["scenario", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=("measured", "mixed"), default="measured")
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 7, 109), default=[42])
    cli.add_argument("--steps", choices=STEPS, type=int, default=960)
    args = cli.parse_args()
    run(args.role, args.seeds, args.steps)
