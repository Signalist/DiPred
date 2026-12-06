"""File-clustered physical metrics and complete actual-lead figures for this study."""
import argparse

import pandas as pd

from analyze_alignment import paired, render
from fit_probe import SCOPES, targets
from kinematics_data import HERE

METRICS = ("mse", "first", "early5", "late5", "dynamic", "mean_field", "lag1", "lag4", "common")
REFERENCES = ("strong_H", "strong_state", "strong_state_history", "native", "simple_refit", "strong_direct",
              "ordinary_ridge", "ordinary_logit", "fforma6", "empirical", "adapt_matrix")
DISPLAY = {"native": "Native", "simple_refit": "SimpleRes", "strong_direct": "Strong direct", "strong_H": "Frozen H+",
           "strong_state": "Previous full state", "ordinary_logit": "Ordinary convex", "kinematic": "Kinematic",
           "base": "Matched base", "displaced": "Shifted kinematics", "material": "Material",
           "eulerian": "Eulerian", "reverse_material": "Reversed transport", "material_direct": "Matched direct",
           "material_history": "History-only material"}


def compare(scope, data, pairs):
    report = []
    for cohort, group in [("all_source", data), *list(data.groupby("domain"))]:
        for a, b in pairs:
            if not {a, b}.issubset(group.arm):
                continue
            for metric in METRICS:
                estimate = paired(group, metric, "arm", a, b)
                if estimate:
                    report.append(dict(scope=scope, cohort=cohort, arm=a, reference=b, metric=metric, **estimate))
    return report


def picks(root, query, display):
    curves = pd.read_csv(root / "curves.csv")
    selected = curves[curves.arm.isin(display)]
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    for (role, domain, rate), frame in selected.groupby(["role", "domain", "rate"]):
        table = frame.groupby(["lead", "arm"]).mse.mean().unstack()
        labels = {k: label for k, label in DISPLAY.items() if k in table}
        assert list(table.index) == list(range(1, 21)) and table[query].notna().all(), query
        render(table, labels, folder / f"{role}_{domain}_rate{rate}")


def bands(records, study):
    found = []
    for name in ("cylinder_low", "cylinder_high"):
        scope = name if study == "projection" else "material_cylinder_high"
        if scope not in records or (study == "material" and name == "cylinder_low"):
            continue
        for run in (("all", "matched_count", name) if study == "projection" else
                    ("material_all", "material_cylinder_high")):
            frame = records[run]
            selected = frame[targets(frame, name)]
            roster = (("kinematic", "base", "displaced", "history", "oracle_native", "strong_state", "strong_H")
                      if study == "projection" else
                      ("material", "eulerian", "reverse_material", "strong_H", "strong_state"))
            pivot = selected[selected.arm.isin(roster)].groupby(["file", "group", "rate", "arm"]).mse.mean().unstack()
            for (file, condition, rate), row in pivot.iterrows():
                found.append(dict(run=run, band=name, file=file, group=condition, rate=rate,
                                  **{f"{k}_mse": row[k] for k in roster}))
    if found:
        table = pd.DataFrame(found)
        table.to_csv(HERE / f"{study}_bands.csv", index=False)
        summary = table.groupby(["run", "band", "rate"]).mean(numeric_only=True)
        summary[[c for c in summary if c.endswith("_mse")]].to_csv(HERE / f"{study}_band_means.csv")


def read_files(scope):
    root = HERE / scope
    frame = pd.read_csv(root / "files.csv.gz")
    prior = HERE.parent / "direction_adaptation" / "screen" / "physical_leads.csv.gz"
    refs = pd.read_csv(prior, usecols=["role", "domain", "file", "group"]).drop_duplicates()
    assert not refs.duplicated(["role", "domain", "file"]).any()
    return frame.merge(refs, on=["role", "domain", "file"], validate="many_to_one")


def run(study, plots=True):
    if study == "budget":
        folder = "material_budget_1800"
        base = ("material", "eulerian", "reverse_material", "material_direct")
        pairs = [(a, b) for a in base for b in base + REFERENCES + ("same_weights_reverse_material",) if a != b]
        rows = compare(folder, read_files(folder), pairs)
        pd.DataFrame(rows).to_csv(HERE / "budget_paired.csv", index=False)
        return
    if study == "projection":
        scopes = SCOPES
        names = ("kinematic", "base", "displaced", "history", "oracle_native", "oracle_history")
        dist = [(a, b) for a in ("kinematic", "oracle_native", "oracle_history") for b in names+REFERENCES if a != b]
        controls = ("kinematic", "base", "displaced")
    else:
        scopes = ("material_all", "material_cylinder_high")
        names = ("material", "eulerian", "reverse_material", "material_direct", "material_history",
                 "same_weights_eulerian", "same_weights_reverse_material")
        dist = [("material", arm) for arm in names[1:] + REFERENCES]
        controls = ("material", "eulerian", "reverse_material", "material_direct", "material_history")
    rows = []
    records = {}
    for scope in scopes:
        data = read_files(scope)
        records[scope] = data
        short = scope.replace("material_", "", 1)
        if short not in ("all", "matched_count"):
            focused = data[targets(data, short)]
            rows.extend(compare(scope + "_held", focused, dist))
        else:
            rows.extend(compare(scope, data, dist))
    pd.DataFrame(rows).to_csv(HERE / f"{study}_paired.csv", index=False)
    bands(records, study)
    if plots:
        anchor = scopes[0]
        picks(HERE / anchor, controls[0],
              set(controls) | {"native", "simple_refit", "strong_direct", "strong_H", "strong_state", "ordinary_logit"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("projection", "material", "budget"))
    p.add_argument("--skip-plots", action="store_true")
    a = p.parse_args()
    run(a.study, plots=not a.skip_plots)
