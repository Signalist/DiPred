"""Test the signed-by-carry interaction on paired original trajectories."""
from pathlib import Path

import numpy as np
import pandas as pd

from causal_state import HERE
from analyze_alignment import paired

TERMS = ("state_carry", "state_direct", "magnitude_carry", "magnitude_direct")
GROUPS = ["role", "domain", "rate"]
KEY = GROUPS + ["file"]


def interaction(frame, metric):
    t = frame.groupby(KEY + ["arm"])[metric].mean().unstack("arm").dropna(subset=list(TERMS))
    prng = np.random.default_rng(2319)
    values = []
    samples = []
    files = 0
    for _, block in t.groupby(level=GROUPS[:2]):
        panel = block.unstack("rate")
        panel = panel.loc[panel.notna().all(axis=1)]
        if not len(panel):
            continue
        a, b, c, d = [panel[z].to_numpy() for z in TERMS]
        ids = prng.integers(len(a), size=(4000, len(a)))
        values.extend(np.log((a.mean(0) * d.mean(0)) / (b.mean(0) * c.mean(0))))
        samples.append(np.log((a[ids].mean(1) * d[ids].mean(1)) / (b[ids].mean(1) * c[ids].mean(1))))
        files += len(panel)
    if not values:
        return {}
    # Positive means that carry improves the signed head more than it improves the magnitude head.
    v = 100 * (1 - np.exp(np.asarray(values).mean()))
    sample = 100 * (1 - np.exp(np.concatenate(samples, axis=1).mean(1)))
    lo, hi = np.quantile(sample, [.025, .975])
    return dict(gain=v, lower=lo, upper=hi, trajectories=files)


def run():
    direct = pd.read_csv(HERE / "strong_replicate" / "files.csv.gz")
    read = pd.read_csv(HERE / "strong_ablation" / "files.csv.gz")
    data = pd.concat([d[d.arm.isin(TERMS)] for d in [direct, read]], ignore_index=True)
    for arm in TERMS:
        assert len(data[data.arm.eq(arm)]) == len(data) // 4
    records = []
    for name, domain in [("all_source", data)] + list(data.groupby("role")):
        for seed, f in [("pooled", domain)] + [(str(s), a) for s, a in domain.groupby("seed")]:
            for m in ("mse", "common", "lag1", "lag4", "dynamic"):
                if m == "common" and name != "sim_validation":
                    continue
                s = interaction(f, m)
                records.append(dict(scope=name, seed=seed, metric=m, comparison="signed_by_carry", **s))
                for a,b in (("state_carry", "magnitude_carry"), ("state_direct", "magnitude_direct"),
                            ("magnitude_carry", "magnitude_direct")):
                    r = paired(f, m, "arm", a, b)
                    records.append(dict(scope=name, seed=seed, metric=m, comparison=f"{a}_vs_{b}", **r))
    pd.DataFrame(records).to_csv(HERE / "strong_ablation" / "signed_attribution.csv", index=False)


if __name__ == "__main__":
    run()
