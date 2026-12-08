"""Score the full lead horizon and attribute residual gains to mean or dynamic changes."""

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_driven import ARMS, BASE, BASELINES, OUT, ROOT
from fit_horizon_state import save_receipt, verify
from physical_fields import KEYS
from physical_scores import fit_scores
from score_components import checked
from score_external import METRICS

DISPLAY = {"native": "Native DiPred", "simple_refit": "SimpleRes", "pure_history": "Strict history ensemble",
           BASE: "Frozen source blend", "driven_recurrent": "Driven recurrence",
           "matched_parallel": "Matched parallel", "initial_only": "Initialization only",
           "motion_recurrent": "Equal-energy motion"}


def equal_files(table, fields, keys):
    return table.groupby([*keys, "file"])[fields].mean().groupby(level=keys).mean()


def score_one(seed, budget):
    run = OUT / f"{seed}_{budget}"
    r = verify(run)
    assert len(r["fits"]) == 12 and r["updates"] == len(r["fits"]) * budget
    for name, digest in r["fits"].items():
        ref = verify(run / name)
        assert ref["updates"] == budget and sha_file(run / name / "receipt.json") == digest
        q = checked(run / name, "train.csv")
        assert q.action_energy.iloc[0] == 0 and q[["initial_grad", "support_grad", "update_grad"]].iloc[1].min() > 0
    raw = checked(run, "physical_leads.csv.gz")
    keys = ["scope", *KEYS, "arm", "checkpoint"]
    assert not raw.duplicated([*keys, "lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    assert raw[raw.arm.eq(BASE)].groupby("scope").file.nunique().eq(16).all()
    act = checked(run, "action_leads.csv.gz")
    np.testing.assert_allclose(act.reference_mse - act.twice_alignment + act.action_energy, act.corrected_mse,
                               rtol=3e-6, atol=2e-9)
    diag = checked(run, "action_decomposition.csv.gz")
    for partition in (("mean", "dynamic"), ("span", "outside")):
        for metric in ("alignment", "energy"):
            np.testing.assert_allclose(sum(diag[f"{a}_{metric}"] for a in partition), diag[f"all_{metric}"],
                                       rtol=1e-4, atol=3e-10)
    return raw, diag.assign(seed=seed), checked(run, "source_scores.csv.gz").assign(seed=seed), sha_file(run / "receipt.json")


def curves(data, folder, budget):
    chart = data[data.arm.isin(DISPLAY) & data.checkpoint.isin((0, budget))]
    rows = []
    for (scope, rate), table in chart.groupby(["scope", "rate"]):
        q = equal_files(table, ["mse"], ["arm", "lead"]).mse.unstack("arm")
        assert q.index.tolist() == list(range(1, 21))
        render(q, DISPLAY, folder / f"{scope}_{rate}")
        rows.append(q.reset_index().assign(scope=scope, rate=rate))
    pd.concat(rows, ignore_index=True).to_csv(folder / "curves.csv", index=False)
    figures = list(folder.glob("*.png"))
    assert len(figures) == 8 and all(Image.open(name).size == (1500, 600) for name in figures)


def run(seeds, budget):
    results = [score_one(s, budget) for s in seeds]
    steps = (120, 240) if budget == 240 else (120, 240, 480)
    raw = pd.concat([r[0] for r in results], ignore_index=True)
    methods = [(a, b) for a in ARMS for b in (BASE, "pure_history", "dipred_expert", "frozen_inverse", *BASELINES)]
    methods += [(ARMS[0], arm) for arm in ARMS[1:]]
    methods.append(("matched_parallel", "initial_only"))
    result = fit_scores(raw, methods, steps)
    suffix = "_".join(map(str, seeds))
    folder = ROOT / f"score_{suffix}_{budget}"
    folder.mkdir(exist_ok=True)
    result.to_csv(folder / "paired.csv", index=False)
    if len(seeds) > 1:
        pd.concat([fit_scores(s[0], methods, steps).assign(seed=k) for s, k in zip(results, seeds)],
                  ignore_index=True).to_csv(folder / "per_seed.csv", index=False)
    equal_files(raw, list(METRICS), ["scope", "arm", "checkpoint"]).to_csv(folder / "absolute.csv")
    diag = pd.concat([r[1] for r in results], ignore_index=True)
    regions = ("all", "span", "outside", "mean", "dynamic")
    cols = ["reference_mse", *[f"{a}_{b}" for a in regions for b in ("alignment", "energy")]]
    ud = equal_files(diag, cols, ["scope", "arm"]).reset_index()
    for region in regions:
        ud[f"{region}_gain_pct"] = 100 * (ud[f"{region}_alignment"] - ud[f"{region}_energy"]) / ud.reference_mse
    ud["cosine"] = ud.all_alignment / (2 * np.sqrt(ud.reference_mse * ud.all_energy))
    ud.to_csv(folder / "decomposition.csv", index=False)
    training = pd.concat([r[2] for r in results], ignore_index=True)
    controls = ["mse", "twice_alignment", "energy"]
    file = equal_files(training, controls, ["medium", "arm", "checkpoint", "fold"]).reset_index()
    totals = file.groupby(["medium", "arm", "checkpoint"], as_index=False)[controls].mean()
    totals["reference_mse"] = totals.medium.map(totals[totals.arm.eq(BASE)].set_index("medium").mse)
    totals["train_gain_pct"] = 100 * (1 - totals.mse / totals.reference_mse)
    totals["cosine"] = totals.twice_alignment / (2 * np.sqrt(totals.reference_mse * totals.energy.clip(lower=1e-16)))
    totals.to_csv(folder / "source_risk.csv", index=False)
    curves(raw, folder, budget)
    save_receipt(folder, "receipt.json", code=sha_file(__file__), runs={str(s): r[3] for s, r in zip(seeds, results)},
                 budget=budget, new_native_denoises=0, new_confirmation_opened=0)
    display = result.query('view=="full" and metric=="mse" and rate==0 and checkpoint==@budget')
    display = display[display.reference.isin((BASE, *ARMS))]
    print(display[["scope", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", default=[42])
    cli.add_argument("--budget", type=int, choices=(240, 480), default=240)
    a = cli.parse_args()
    run(a.seeds, a.budget)
