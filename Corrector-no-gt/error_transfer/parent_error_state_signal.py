"""Locate which signed parts of a measured parent error survive into the next window."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, sha
from .parent_error_trajectory import paths
from .residual_change_data import segments
from .data import ROOT

TAG = "parent_error_state_signal"
R = ROOT / "results"
ARMS = {
    "current": (0, 1),
    "released": (0, 1, 2),
    "first_five": (0, 1, 2, 3),
    "last_five": (0, 1, 2, 4),
    "window_mean": (0, 1, 2, 5),
    "last_change": (0, 1, 2, 6),
    "last_and_change": (0, 1, 2, 4, 6),
    "other_origin": (0, 1, 2, 7),
}


class Inputs:
    def __init__(self, seed, role, std):
        path, meta = paths(seed, role)
        manifest = json.loads(meta.read_text())
        assert sha(path) == manifest["sha256"]
        obj = torch.load(path, map_location="cpu")
        assert obj["config"] == manifest["config"]
        self.values = {key: segments(obj[key].flatten(0, 1).float()).unflatten(0, (-1, 10))
                       for key in ("raw", "correction", "error")}
        self.rows = pd.DataFrame(obj["config"]["rows"], columns=["file", "origin", "condition"])
        self.base = obj["mse"] / obj["config"]["scale"]**2
        self.units = std.cpu()/obj["config"]["scale"]
        self.other = np.arange(len(self.rows))
        for _, group in self.rows.groupby("file", sort=False):
            ids = group.index.to_numpy()
            self.other[ids] = np.roll(ids, 1)
        self.weight = 1/(self.rows.groupby("file").file.transform("size") *
                         self.rows.groupby("condition").file.transform("nunique") * self.rows.condition.nunique())

    def window(self, j):
        raw, issued, label = [self.values[key] for key in ("raw", "correction", "error")]
        parent = label[:, j-1]
        delta = (raw[:, j]-raw[:, j-1])*self.units-issued[:, j-1]
        first, last = parent[:, :, :1], parent[:, :, -1:]
        mean, final_change = parent.mean(2, keepdim=True), last-parent[:, :, -2:-1]
        alternate = label[self.other, j-1, :, -1:]
        # Expose the identical legal current inputs and released state in every measured comparison.
        inputs = [delta, issued[:, j], issued[:, j-1], first, last, mean, final_change, alternate]
        target = label[:, j]
        return torch.stack([value.expand_as(target) for value in inputs], dim=3), target


def train(data):
    gram = 0.
    mass = torch.as_tensor(data.weight.to_numpy(), dtype=torch.float64)
    for j in range(1, 10):
        x, target = data.window(j)
        # Learn distinct responses at the four within-window leads for each velocity component.
        y = torch.cat((x, target.unsqueeze(3)), dim=3).flatten(4).double()
        measured = y @ y.mT / y.shape[-1]
        gram = gram + (measured*mass[:, None, None, None, None]).sum(0).numpy()
    filters = {}
    for name, ids in ARMS.items():
        xx = gram[:, :, ids, :][:, :, :, ids]
        diag = xx.diagonal(axis1=-2, axis2=-1)
        inverse = xx + .05*np.maximum(diag, 1e-5)[...,None]*np.eye(len(ids))
        coefficient = np.linalg.solve(inverse, gram[:, :, ids, -1:])[...,0]
        filters[name] = torch.from_numpy(coefficient).float()
    return filters


def score(data, filters, seed, role):
    rows = []
    for j in range(1, 10):
        inputs, target = data.window(j)
        for name, coefficients in filters.items():
            pred = torch.einsum("bcsyhw,csy->bcshw", inputs[:, :, :, ARMS[name]], coefficients)
            d = target-pred
            t = target-target.mean(2, keepdim=True)
            e = d-d.mean(2, keepdim=True)
            scores = (target.square().mean((1, 2, 3, 4)), d.square().mean((1, 2, 3, 4)),
                      t.square().mean((1, 2, 3, 4)), e.square().mean((1, 2, 3, 4)))
            table = data.rows.assign(seed=seed, role=role, t=20*j, arm=name, base=data.base[:, j].numpy())
            rows.append(table.assign(**dict(zip(("target", "error", "wave", "wave_error"), [v.numpy() for v in scores]))))
    return pd.concat(rows, ignore_index=True)


def summary(table):
    report = []
    fields = ["base", "target", "error", "wave", "wave_error"]
    for (seed, role, arm), g in table.groupby(["seed", "role", "arm"]):
        for lo, hi in ((21, 40), (21, 200), (161, 200)):
            part = g[(g.t>=lo-1)&(g.t<hi)]
            values = part.groupby(["condition", "file"])[fields].mean().groupby(level=0).mean()
            for re, v in [("equal_Re", values.mean()), *values.iterrows()]:
                report.append(dict(seed=seed, role=role, arm=arm, lo=lo, hi=hi, condition=re,
                    full_pp=100*(v.target-v.error)/v.base, wave_pp=100*(v.wave-v.wave_error)/v.base))
    d = pd.DataFrame(report)
    d.to_csv(R / f"{TAG}_summary.csv", index=False)
    print(d.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200')
          .round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=(42, 7))
    args = p.parse_args()
    torch.set_num_threads(4)
    native_std = torch.load(CHECKPOINT, map_location="cpu")["normalization"]["std"]
    frames, weights = [], {}
    for seed in args.seeds:
        fit, dev = [Inputs(seed, role, native_std) for role in ("fit", "dev")]
        coefficient = train(fit)
        weights[seed] = coefficient
        for role, data in (("fit", fit), ("dev", dev)):
            frames.append(score(data, coefficient, seed, role))
    report = pd.concat(frames, ignore_index=True)
    report.to_csv(R / f"{TAG}_files.csv.gz", index=False)
    torch.save(weights, ROOT / "weights" / f"{TAG}.pt")
    summary(report)
