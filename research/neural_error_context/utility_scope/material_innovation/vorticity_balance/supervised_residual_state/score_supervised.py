"""Measure state recovery, learned forecasting, and the frozen-direction probe."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_dictionary import OUTPUT, STEPS
from fit_horizon_state import save_receipt
from fit_recurrent_rotation import SHELF as RECURRENCE
from fit_supervised import ROOT, SHELF
from physical_scores import fit_scores
from score_components import checked
from score_coverage import compare
from score_decoder import fit_table
from score_dictionary import BASELINES, NAMES, curves
from score_grouped import grouped_bounds
from score_medium import METRICS, phases
from score_window import assert_common
from state_model import ARMS

NAMES.update(lag_supervised="Supervised prior state", current_supervised="Supervised current state",
             lag_points_only="Prior state, points only", lag_shifted_labels="Temporally shifted labels")


def later_only(values, pairs):
    score = []
    fields = ["domain", "group", "file", "clock", "label"]
    for scope, panel in values[values.lead.gt(1)].groupby("scope"):
        for at in STEPS:
            active = panel[panel.checkpoint.isin((0, at))]
            g = active.assign(clock=active.rate, label=active.arm).groupby(fields, as_index=False).mse.mean()
            for name, ref in pairs:
                if not {name, ref} <= set(g.label):
                    continue
                bounds, n = grouped_bounds(g, "mse", name, ref)
                for row in compare(g, "mse", name, ref):
                    if row["domain"] != "macro":
                        r = row["rate"]
                        score.append(dict(scope=scope, view="lead_2_20", checkpoint=at, arm=name, reference=ref,
                                          metric="mse", groups=n, group_lo=bounds[0, r], group_hi=bounds[1, r], **row))
    return pd.DataFrame(score)


def state_tables(src, out, arms=ARMS):
    values = pd.concat([checked(path, "state_leads.csv.gz") for path in src], ignore_index=True)
    np.testing.assert_allclose(values.target_mse-values.twice_alignment+values.state_energy,
                               values.state_error, rtol=3e-6, atol=2e-9)
    metrics = ["target_mse", "state_error", "twice_alignment", "state_energy"]
    base = ["scope", "rate", "checkpoint", "arm"]
    by_file = values.groupby([*base, "file", "group"])[metrics].mean().reset_index()
    by_file.assign(state_skill_pct=100*(1-by_file.state_error/by_file.target_mse)).to_csv(
        out / "state_by_file.csv", index=False)
    by_lead = values.groupby([*base, "lead", "file"])[metrics].mean().groupby([*base, "lead"]).mean().reset_index()
    by_lead.assign(state_skill_pct=100*(1-by_lead.state_error/by_lead.target_mse)).to_csv(
        out / "state_by_lead.csv", index=False)
    pooled = by_file.groupby(base)[metrics].mean().reset_index()
    pooled.assign(state_skill_pct=100*(1-pooled.state_error/pooled.target_mse),
                  alignment_pct=100*pooled.twice_alignment/pooled.target_mse,
                  energy_pct=100*pooled.state_energy/pooled.target_mse).to_csv(out / "state_summary.csv", index=False)
    pooled = by_file.assign(domain=by_file.scope, clock=by_file.rate, label=by_file.arm)
    zero = pooled[pooled.arm.eq(arms[0])].assign(label="zero", state_error=lambda x: x.target_mse)
    paired = []
    for (scope, step), group in pd.concat((pooled, zero), ignore_index=True).groupby(["scope", "checkpoint"]):
        pairs = [(arm, "zero") for arm in arms]
        pairs.extend((arms[0], control) for control in arms[1:])
        for arm, ref in pairs:
            bounds, n = grouped_bounds(group, "state_error", arm, ref)
            for row in compare(group, "state_error", arm, ref):
                if row["domain"] != "macro":
                    r = row["rate"]
                    paired.append(dict(scope=scope, checkpoint=step, arm=arm, reference=ref, groups=n,
                                       group_lo=bounds[0, r], group_hi=bounds[1, r], **row))
    table = pd.DataFrame(paired)
    table.to_csv(out / "state_paired.csv", index=False)
    return table


def run(seeds):
    paths = [SHELF / str(seed) for seed in seeds]
    raw = [checked(path, "physical_leads.csv.gz") for path in paths]
    frozen_path = OUTPUT / "42"
    frozen = checked(frozen_path, "physical_leads.csv.gz")
    recurrence_path = RECURRENCE / "42"
    recurrence = checked(recurrence_path, "physical_leads.csv.gz")
    legacy, _, _, references = fit_table()
    base = ("issued", "frozen", "free_tangent", "amplitude_only")
    recurrent = ("parallel_state", "recurrent_four")
    refs = (*base, *recurrent, *BASELINES)
    previous = pd.concat((frozen[frozen.arm.isin(base)], recurrence[recurrence.arm.isin(recurrent)],
                          legacy[legacy.arm.isin(BASELINES)]), ignore_index=True)
    values = pd.concat((*raw, previous), ignore_index=True)
    assert_common(values)
    pairs = [(arm, ref) for arm in ARMS for ref in refs]
    pairs.extend((ARMS[0], arm) for arm in ARMS[1:])
    probes = [f"probe_{mode}_{arm}" for mode in ("previous", "current") for arm in ARMS]
    pairs.extend((arm, "issued") for arm in probes)
    out = ROOT / ("score_" + "_".join(map(str, seeds)))
    out.mkdir(exist_ok=True)
    table = pd.concat((fit_scores(values, pairs, STEPS), later_only(values, pairs)), ignore_index=True)
    table.to_csv(out / "paired.csv", index=False)
    absolute = phases(values)
    absolute.to_csv(out / "file_scores.csv", index=False)
    absolute.groupby(["scope", "rate", "arm", "checkpoint"])[list(METRICS)].mean().to_csv(
        out / "absolute_scores.csv")
    scores = state_tables(paths, out)
    curves(values, out, 480, {"native", "issued", "free_tangent", *ARMS})
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)),
                 sources={str(p.relative_to(ROOT.parent)): sha_file(p / "receipt.json")
                          for p in (*paths, frozen_path, recurrence_path, *references)},
                 new_native_denoises=0, new_confirmation_opened=0)
    subset = table.query("view=='full' and rate==0 and metric=='mse' and checkpoint==480")
    print(subset[subset.reference.isin(("issued", *ARMS[1:]))][
        ["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False), flush=True)
    print(scores.query("rate==0 and checkpoint==480 and reference=='zero'")[["scope", "arm", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", choices=(42, 7, 109), type=int, default=[42], nargs="+")
    run(cli.parse_args().seeds)
