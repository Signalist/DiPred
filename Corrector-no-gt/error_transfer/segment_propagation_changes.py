"""Measure the errors in consecutive five-frame residual changes on each policy's own path."""
import pandas as pd

from .data import ROOT
from .segment_propagation import ARMS
from .segment_propagation_score import name


def summarize():
    result = ROOT / "results"
    rows = []
    for seed in (42, 7):
        for extra in (False, True):
            for arm in ARMS:
                stem = name("segment", arm, seed, 16, "trained", extra)
                data = pd.read_csv(result / (stem+"_dynamics.csv.gz"))
                primary = data.query("20<=t<200")
                stats = ["error_change", "direct_change", "persistence_change", "gate_abs"]
                for where, subset in (("all", primary), ("window_boundary", primary[primary.t%20==0]),
                                      ("inside_window", primary[primary.t%20!=0])):
                    f = subset.groupby(["condition", "file"])[stats].mean()
                    assert len(f) == 12
                    by = f.groupby(level=0).mean()
                    for cond, v in [("equal_Re", by.mean()), *by.iterrows()]:
                        rows.append(dict(seed=seed, cohort="extra" if extra else "dev", segment=where, arm=arm,
                            condition=cond, estimate_change_mse=v.error_change, direct_change_mse=v.direct_change,
                            unchanged_mse=v.persistence_change, gain_vs_direct_pct=100*(1-v.error_change/v.direct_change),
                            gain_vs_unchanged_pct=100*(1-v.error_change/v.persistence_change), gate_abs=v.gate_abs))
    out = pd.DataFrame(rows)
    keys = ["seed", "cohort", "segment", "condition"]
    mean = out[out.arm=="mean"][keys+["estimate_change_mse"]].rename(columns={"estimate_change_mse":"mean_policy_mse"})
    out = out.merge(mean, on=keys, validate="many_to_one")
    out["gain_vs_retrained_mean_pct"] = 100*(1-out.estimate_change_mse/out.mean_policy_mse)
    out.to_csv(result/"segment_propagation_changes.csv", index=False)


if __name__ == "__main__":
    summarize()
