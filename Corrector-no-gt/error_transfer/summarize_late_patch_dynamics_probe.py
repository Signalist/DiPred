"""Estimate paired late-rollout probe differences at the trajectory level."""
import json

import pandas as pd

from flow import sha
from .late_patch_dynamics_probe import TAG
from .parent_innovation_denoising_score import gain_difference
from .train_signed_field import R


def main():
    path = R / f"{TAG}_windows.csv.gz"
    ledger = json.loads((R / f"{TAG}_verification.json").read_text())
    assert sha(path) == ledger["output"]
    raw = pd.read_csv(path)
    columns = ["total", "ordered_gain", "energy_sorted_gain", "raw_only_gain", "released_in_chart_gain", "capture"]
    summaries = []
    for role, cohort in raw.groupby("role"):
        for t, rows in (*cohort.groupby("t"), ("late", cohort[cohort.t >= 380])):
            scores = rows.groupby(["condition", "file", "chart"])[columns].mean().unstack()
            assert (scores.total.physical == scores.total.source_difference).all()
            table = scores["capture"].assign(field_energy=scores.total.physical)
            summaries.append(dict(role=role, t=t, chart="cross_chart", measure="capture",
                                  **gain_difference(table, "source_difference", "physical")))
            for chart in ("physical", "source_difference"):
                table = scores.xs(chart, axis=1, level="chart").rename(columns={"total": "field_energy"})
                table["zero"] = 0.
                for control in ("zero", "energy_sorted_gain", "raw_only_gain", "released_in_chart_gain"):
                    summaries.append(dict(role=role, t=t, chart=chart, measure=f"ordered_vs_{control}",
                                          **gain_difference(table, "ordered_gain", control)))
                summaries.append(dict(role=role, t=t, chart=chart, measure="raw_only_vs_zero",
                                      **gain_difference(table, "raw_only_gain", "zero")))
    results = pd.DataFrame(summaries)
    results.to_csv(R / f"{TAG}_paired.csv", index=False)
    print(results[results.t == "late"].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
