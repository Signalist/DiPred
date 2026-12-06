"""Compare paired trajectories and render physical loss and correction rates at all 20 leads."""
import argparse
from pathlib import Path

import pandas as pd

from causal_state import HERE, SIGNED
from analyze_alignment import paired, render

METRICS = ("mse", "dynamic", "mean_field", "lag1", "lag4", "common", "first", "early5", "late5")
BASE = ("old_full", "old_history", "signed_free", "signed_history", "fixed_H", "ordinary_ridge",
        "ordinary_logit", "simple_refit", "strong_direct", "native")
DISPLAY = {"native": "Native DiPred", "simple_refit": "SimpleRes", "fixed_H": "Fixed history",
           "old_full": "Prior strong full input", "old_history": "Prior strong history",
           "state_direct": "Direct full input", "state_carry": "Adaptive carry",
           "state_fixed": "Fixed half carry", "history_direct": "Direct history", "history_carry": "History carry",
           "history_fixed": "History half carry", "ordinary_logit": "Ordinary convex", "signed_free": "Earlier signed head"}


def older_frame(filename, own, n):
    source = pd.read_csv(SIGNED / "neural_free" / filename)
    source = source[source.arm.isin(["free", "history_free"])]
    ids = ["role", "domain", "rate", "file", "seed"] if filename == "files.csv.gz" else [
        "role", "domain", "rate", "lead", "seed"]
    base = own[n].drop_duplicates(ids)[ids]
    selected = source.merge(base, on=ids, validate="many_to_one")
    assert len(selected) == 2 * len(base)
    return selected.assign(arm=selected.arm.map({"free": "signed_free", "history_free": "signed_history"}))


def neural(folder):
    files = pd.read_csv(folder / "files.csv.gz")
    files = pd.concat([files, older_frame("files.csv.gz", files, files.arm.eq("state_carry"))], ignore_index=True)
    pairs = [("state_carry", b) for b in ("state_direct", "state_fixed", "history_carry", "history_direct",
                                             "history_fixed") + BASE if b in set(files.arm)]
    pairs += [("history_carry", b) for b in ("history_direct", "history_fixed", "old_history", "fixed_H")
              if b in set(files.arm)]
    scopes = [("all_source", files)] + [(role, part) for role, part in files.groupby("role")]
    rows = []
    for scope, data in scopes:
        groups = [("pooled", data)] + [(str(s), part) for s, part in data.groupby("seed")]
        for seed, frame in groups:
            for a, b in pairs:
                for m in METRICS:
                    if m == "common" and scope != "sim_validation":
                        continue
                    estimate = paired(frame, m, "arm", a, b)
                    if estimate:
                        rows.append(dict(scope=scope, seed=seed, arm=a, reference=b, metric=m, **estimate))
    pd.DataFrame(rows).to_csv(folder / "paired_intervals.csv", index=False)
    c = pd.read_csv(folder / "curves.csv")
    c = pd.concat([c, older_frame("curves.csv", c, c.arm.eq("state_carry"))], ignore_index=True)
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    for (role, d, rate), part in c.groupby(["role", "domain", "rate"]):
        x = part.groupby(["lead", "arm"]).mse.mean().unstack()
        labels = {k: v for k, v in DISPLAY.items() if k in x and x[k].notna().all()}
        render(x, labels, out / f"{role}_{d}_rate{rate}")
    assert len(list(out.glob("*.png"))) == 22


def memory(folder):
    p = pd.read_csv(folder / "memory_files.csv.gz")
    rows = []
    for scope, frame in [("all_source", p)] + list(p.groupby("role")):
        for a, group in frame.groupby("arm"):
            for ref in ("fixed_gate", "reset"):
                if ref not in group["mode"].unique():
                    continue
                for m in ("mse", "lag1", "lag4", "delta_lag1"):
                    z = paired(group, m, "mode", "fit", ref)
                    if z:
                        rows.append(dict(scope=scope, arm=a, reference=ref, metric=m, **z))
    pd.DataFrame(rows).to_csv(folder / "memory_interventions.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    a = p.parse_args()
    for folder in a.folders:
        neural(folder)
        if (folder / "memory_files.csv.gz").is_file():
            memory(folder)
