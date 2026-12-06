"""Original-trajectory inference for direction adaptation and its diagnostic controls."""
from pathlib import Path

import numpy as np
import pandas as pd

from episode_data import HERE
from analyze_alignment import paired, render

METRICS = ("mse", "dynamic", "lag1", "lag4", "common", "first", "early5", "late5", "mean_field", "fluctuation")
DISPLAY = {"native": "Native DiPred", "simple_refit": "SimpleRes", "strong_H": "Frozen H+",
           "strong_state": "Previous full-input state", "strong_direct": "Strong direct",
           "adapt_matrix": "Local matrix", "adapt_scalar": "Local scalar", "adapt_amortized": "Matched direct increment",
           "adapt_displaced": "Displaced training", "check_signed": "Signed in-window check",
           "ordinary_logit": "Ordinary convex", "directed_matrix": "Matrix-only direction",
           "directed_scalar": "Scalar-only direction"}


def comparisons(folder, arm, refs):
    f = pd.read_csv(folder / "files.csv.gz")
    if folder.name.startswith("held_"):
        held = folder.name[5:]
        groups = [("held_family", f[f.domain.eq(held)]),
                  ("other_source", f[~f.domain.eq(held)])]
    else:
        groups = [("cylinder_scope", f[f.domain.eq("numerical_cylinder")]),
                  ("fsi_scope", f[f.domain.eq("numerical_fsi")])]
    groups += [("all_source", f)] + list(f.groupby("role"))
    report = []
    for name, g in groups:
        for ref in refs:
            if ref not in g.arm.unique() or arm not in g.arm.unique():
                continue
            for metric in METRICS:
                if metric == "common" and not (g.role == "sim_validation").all():
                    continue
                a = paired(g, metric, "arm", arm, ref)
                if a:
                    report.append(dict(scope=name, arm=arm, reference=ref, metric=metric, **a))
    pd.DataFrame(report).to_csv(folder / "paired_intervals.csv", index=False)


def oracle():
    f = pd.read_csv(HERE / "oracle" / "files.csv")
    rows = []
    for (role, direction), a in f.groupby(["role", "direction"]):
        for method, ref in [("scalar", "unchanged"), ("turn", "scalar"), ("turn", "spatial_two"),
                            ("matrix", "spatial_four"), ("matrix", "turn")]:
            q = paired(a, "mse", "probe", method, ref)
            rows.append(dict(role=role, direction=direction, probe=method, reference=ref, **q))
    pd.DataFrame(rows).to_csv(HERE / "oracle" / "rank_controls.csv", index=False)


def shared_bootstrap(left, right, name):
    cols = ["role", "domain", "file", "rate", "seed", "arm"] + list(METRICS)
    a, b = [pd.read_csv(HERE / v / "files.csv.gz")[cols].query('arm=="adapt_matrix"')
            for v in (left, right)]
    a = a[a.domain.eq(name)].assign(arm="full")
    b = b[b.domain.eq(name)].assign(arm=right)
    assert len(a) == len(b)
    p = pd.concat([a, b], ignore_index=True)
    return [dict(family=name, marker=right, metric=m, **paired(p, m, "arm", "full", right)) for m in METRICS]



def conditions():
    folders = ("screen", "size_matched", "condition_low", "condition_high")
    files = {name: pd.read_csv(HERE / name / "files.csv.gz") for name in folders}
    report = []
    for band in ("low", "high"):
        held = f"condition_{band}"
        identity = pd.read_json(HERE / held / "adapt_matrix_42_1800_identity.json", typ="series")
        conditions = dict(identity["removed"]["sim_validation"])
        for name in ("screen", "size_matched", held):
            scope = files[name]
            scope = scope[scope.domain.eq("numerical_cylinder") & scope.file.isin(conditions)]
            index = ("file", "rate")
            table = scope.pivot(index=list(index), columns="arm", values="mse")
            for rate in (1, 2):
                selected = table.xs(rate, level="rate")
                assert set(selected.index) == set(conditions)
                for file, row in selected.iterrows():
                    report.append(dict(band=band, threshold=identity["threshold"], rate=rate,
                                       evaluation=name, file=file, reynolds=conditions[file],
                                       matrix_mse=row.adapt_matrix, h_plus_mse=row.strong_H,
                                       strong_state_mse=row.strong_state, native_mse=row.native,
                                       simple_mse=row.simple_refit))
    table = pd.DataFrame(report)
    table.to_csv(HERE / "condition_files.csv", index=False)
    means = table.groupby(["band", "threshold", "rate", "evaluation"])[
        ["matrix_mse", "h_plus_mse", "strong_state_mse", "native_mse", "simple_mse"]].mean()
    for arm in ("h_plus", "strong_state", "native", "simple"):
        means[f"gain_vs_{arm}_pct"] = 100 * (1 - means.matrix_mse / means[f"{arm}_mse"])
    means.to_csv(HERE / "condition_summary.csv")


def plot(folder):
    source = pd.read_csv(folder / "curves.csv")
    d = folder / "figures"
    d.mkdir(exist_ok=True)
    groups = source.groupby(["role", "domain", "rate"])
    assert len(groups) == 11
    for (role, name, rate), sub in groups:
        a = sub.groupby(["lead", "arm"]).mse.mean().unstack()
        pick = {k: v for k, v in DISPLAY.items() if k in a.columns and a[k].notna().all()}
        render(a, pick, d / f"{role}_{name}_rate{rate}")


def run():
    oracle()
    conditions()
    comparisons(HERE / "screen", "adapt_matrix", ["strong_H", "strong_state", "adapt_scalar", "adapt_amortized",
                "adapt_displaced", "adapt_history", "uniform_local", "uniform_weights", "drop_response",
                "ordinary_logit", "native", "simple_refit", "strong_direct"])
    comparisons(HERE / "constrained", "directed_matrix", ["strong_H", "strong_state", "directed_scalar"])
    comparisons(HERE / "checked", "check_signed", ["strong_H", "strong_state", "check_magnitude", "check_displaced",
                "ordinary_logit", "native", "simple_refit", "strong_direct"])
    for fam in ["numerical_cylinder", "numerical_fsi"]:
        comparisons(HERE / ("held_" + fam), "adapt_matrix",
                    ["strong_H", "adapt_displaced", "adapt_scalar", "adapt_amortized", "strong_state", "ordinary_logit"])
    results = []
    for left, right, fam in [("screen", "held_numerical_cylinder", "numerical_cylinder"),
            ("screen", "held_numerical_fsi", "numerical_fsi"), ("screen", "size_matched", "numerical_cylinder"),
            ("size_matched", "held_numerical_cylinder", "numerical_cylinder")]:
        results.extend(shared_bootstrap(left, right, fam))
    pd.DataFrame(results).to_csv(HERE / "family_transfer.csv", index=False)
    for p in ("screen", "checked"):
        plot(HERE / p)


if __name__ == "__main__":
    run()
