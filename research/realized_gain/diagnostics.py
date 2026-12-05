"""Physical loss cross terms, gain forecasts, costs and trajectory-level displays."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from .common import CACHE, OUT, unpack, write_json
from .controller import Control


def complementarity():
    rows = []
    lock = json.loads((OUT / "lock.json").read_text())
    weights = np.r_[1-sum(lock["fixed"]), lock["fixed"]]
    for role in ("fit", "val"):
        d = pd.read_csv(OUT / f"source-{role}.csv.gz")
        for f, g in d.groupby("file"):
            base, a, q = unpack(g)
            error = np.empty((len(g), 3, 3))
            error[:, 0, 0] = base
            error[:, 0, 1:] = base[:, None] - a / 2
            error[:, 1:, 0] = error[:, 0, 1:]
            error[:, 1:, 1:] = base[:, None, None] - (a[:, None, :] + a[:, :, None]) / 2 + q
            matrix = error.mean(axis=0)
            rows.append(dict(role=role, file=f,
                              **{f"error_{i}{j}":matrix[i,j] for i in range(3) for j in range(i,3)},
                              naive=weights @ matrix.diagonal(), exact=weights @ matrix @ weights))
    pd.DataFrame(rows).to_csv(OUT / "cross-terms.csv", index=False)


def costs():
    l = json.loads((OUT / "lock.json").read_text())
    d = pd.read_csv(OUT / "source-val.csv.gz")
    from time import perf_counter
    times = []
    for _, g in d.groupby("file"):
        ctl = Control(l)
        _, a, q = unpack(g)
        flows = g[[f"h{i}" for i in range(12)]].values
        for f, aa, qq in zip(flows, a, q):
            t = perf_counter()
            ctl.issue(f, qq)
            ctl.reveal(aa)
            times.append((perf_counter()-t)*1000)
    def nbytes(path):
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    tickets = pd.concat([pd.read_csv(OUT / f"receipts-{role}.csv.gz") for role in ("dev", "test")])
    write_json(OUT / "costs.json",dict(gpu=torch.cuda.get_device_name(0), new_backbone_calls_observed_refresh=0,
        training_seconds=l["training_seconds"], all_controller_cpu_ms_median=float(np.median(times)),
        all_controller_cpu_ms_p95=float(np.percentile(times,95)),
        issue_all_fields_and_features_ms_median=float(tickets.controller_ms.median()),
        issue_all_fields_and_features_ms_p95=float(tickets.controller_ms.quantile(.95)),
        field_storage_bytes={r:nbytes(CACHE / "issued" / r) for r in ("dev", "test", "dev-classic","test-classic")},
        source_field_storage_bytes=nbytes(CACHE / "source"), lock_bytes=(OUT / "lock.json").stat().st_size,
        parameters_primary=np.asarray(l["models"]["both"]["coef"]).size,
        probe_parameters_primary=np.asarray(l["models"]["both"]["probe"]).size))


def plots():
    f = pd.read_csv(OUT / "conditions.csv.gz").query("phase=='all' and component=='total'")
    d = f.groupby(["re","arm"]).mse.mean().unstack()
    s = pd.read_csv(OUT / "extension" / "spectrum.csv").groupby(["step","kind"]).mse.mean().unstack()
    fig, axes = plt.subplots(1,2, figsize=(10,3.7), constrained_layout=True)
    x = np.arange(len(d))
    for dx, arm, label in [(-.22,"P1","Online ridge"),(0.,"stack","Prefix stacking"),(.22,"both","Learned weights")]:
        axes[0].bar(x+dx,100*(1-d[arm]/d.P0),width=.22,label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(int(v)) for v in d.index],rotation=30)
    axes[0].set_xlabel("Held-out Reynolds number");axes[0].set_ylabel("MSE reduction vs frozen ridge (%)")
    axes[0].axhline(0,color="black",lw=.6);axes[0].legend(fontsize=8)
    axes[1].plot(s.index,s.B*1e6,label="B, supervised")
    axes[1].plot(s.index,s.C*1e6,label="C, differentiable solver")
    axes[1].axhline(86.3662,color="black",ls="--",label="Locked online ridge")
    axes[1].axvline(800,color="gray",ls=":",lw=.8)
    axes[1].set_xlabel("Training steps (seed 42)");axes[1].set_ylabel("Warm validation MSE × 1e6")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "comparison.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    complementarity()
    costs()
    plots()
