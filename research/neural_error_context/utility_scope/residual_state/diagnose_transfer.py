"""Locate failed transfer in signed alignment or correction energy without changing a prediction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from causal_state import HERE

KEYS = ["role", "domain", "file", "member", "origin", "rate", "seed"]
METRICS = ("mse", "center", "alignment", "energy", "wrong_with_any_positive_scale",
           "over_scaled", "oracle_nonnegative", "oracle_signed", "net")


def diagnose(path, anchor, output):
    cols = KEYS + ["lead", "arm", "mse", "dot", "energy"]
    raw = pd.read_csv(path, usecols=lambda x: x in cols, low_memory=False)
    if "rate" not in raw:
        raw["rate"] = 1
    if "member" not in raw:
        raw["member"] = 0
    keep = raw.arm.isin(["state_direct", "state_carry", "state_fixed", "history_carry", anchor])
    g = raw[keep].groupby(KEYS + ["arm"])[["mse", "dot", "energy"]].mean()
    h = g.xs(anchor, level="arm").mse.rename("center")
    u = g.loc[g.index.get_level_values("arm") != anchor].join(h, validate="many_to_one")
    u = u.rename(columns={"dot": "alignment"})
    H, A, E = (u[k].to_numpy() for k in ("center", "alignment", "energy"))
    predicted = H - 2 * A + E
    assert np.allclose(u.mse, predicted, atol=3e-8, rtol=4e-5), np.max(np.abs(u.mse - predicted))
    u["wrong_with_any_positive_scale"] = A <= 0
    u["over_scaled"] = (A > 0) & (2 * A < E)
    for name, low in (("oracle_nonnegative", 0), ("oracle_signed", -1)):
        c = np.clip(A / np.maximum(E, 1e-20), low, 1)
        u[name] = H + c * c * E - 2 * c * A
    u["net"] = H - u.mse
    u.to_csv(output / "transfer_windows.csv.gz")
    flat = ["role", "domain", "rate", "seed", "file", "arm"]
    f = u.groupby(level=flat)[list(METRICS)].mean()
    f.to_csv(output / "transfer_files.csv.gz")
    dat = f.groupby(level=[k for k in flat if k != "file"]).mean()
    for m in ("mse", "oracle_nonnegative", "oracle_signed"):
        dat[m + "_gain_pct"] = 100 * (1 - dat[m] / dat.center)
    dat.to_csv(output / "transfer_domains.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "strong_replicate")
    args = p.parse_args()
    out = args.out
    diagnose(out / "physical_leads.csv.gz", "old_history", out)
    dev = out / "development"
    diagnose(dev / "physical_leads.csv.gz", "strong_frozen_history", dev)
