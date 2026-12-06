"""Repeat coverage contrasts across three seeds without increasing sample count."""

import pandas as pd

from analyze_alignment import paired, render
from coverage_splits import CYLINDER, HERE
from score_calibrator import METRICS


ARMS = ("near_zero", "blocked_zero", "frozen_center", "native", "simple_refit", "strong_direct",
        "ordinary_logit", "empirical", "strong_H", "prior_prefix")
DISPLAY = {"native": "Native", "simple_refit": "SimpleRes", "frozen_center": "Frozen strong state",
           "prior_prefix": "Prior prefix, all conditions", "near_zero": "Nearby conditions retained",
           "blocked_zero": "Nearby conditions excluded"}


def run():
    sources = [HERE / "screen", HERE / "repeat"]
    file = pd.concat((pd.read_csv(root / "files.csv.gz") for root in sources), ignore_index=True)
    file = file[file.domain.eq(CYLINDER) & file.arm.isin(ARMS)]
    assert file.file.nunique() == 8
    key = ["role", "domain", "file", "rate", "fold", "arm"]
    assert not file.duplicated(key + ["seed"]).any()
    assert file.groupby(key).seed.nunique().eq(3).all()
    file.to_csv(HERE / "matched_seed_files.csv", index=False)
    partitions = [("all", file), *((f"rate{r}", x) for r, x in file.groupby("rate")),
                  *((f"gap{g}", x) for g, x in file.groupby("fold")),
                  *((f"gap{g}_rate{r}", x) for (g, r), x in file.groupby(["fold", "rate"]))]
    metrics = []
    for name, partition in partitions:
        for seed in (42, 7, 109, "mean_risk"):
            rows = partition if seed == "mean_risk" else partition[partition.seed.eq(seed)]
            for arm in ("near_zero", "blocked_zero"):
                for ref in ARMS:
                    if ref == arm:
                        continue
                    for metric in METRICS:
                        value = paired(rows, metric, "arm", arm, ref)
                        metrics.append(dict(cohort=name, seed=seed, arm=arm, reference=ref,
                                            metric=metric, **value))
    pd.DataFrame(metrics).to_csv(HERE / "matched_seed_pairs.csv", index=False)
    traces = pd.concat((pd.read_csv(root / "curves.csv") for root in sources), ignore_index=True)
    traces = traces[traces.arm.isin(DISPLAY)]
    summary = traces.groupby(["rate", "lead", "arm"]).mse.mean().reset_index()
    output = HERE / "summary_figures"
    output.mkdir(exist_ok=True)
    summary.to_csv(output / "coverage_curves.csv", index=False)
    for rate, part in summary.groupby("rate"):
        render(part.pivot(index="lead", columns="arm", values="mse"), DISPLAY, output / f"rate{rate}")


if __name__ == "__main__":
    run()
