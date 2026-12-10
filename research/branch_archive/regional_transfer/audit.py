"""Reconcile published and new issues from observations and benchmark synchronized GPU work."""

import json
import time
import h5py
import numpy as np
import pandas as pd
import torch
from context_net import predict, saved
from state_data import file_hash, CHECKPOINT
from flow import RAW
from fit import center
from fit_state import WEIGHTS
from queries import NAMES, averages
from members import Sampler
from publish import RegionalForecast
from data import OUT, HERE, CACHE, ROLES, data, jsonout
from law import ROOT as PRIOR


def timing(f):
    for _ in range(3):
        f()
    v = []
    for _ in range(20):
        torch.cuda.synchronize()
        start = time.perf_counter()
        f()
        torch.cuda.synchronize()
        v.append(1000 * (time.perf_counter() - start))
    return float(np.median(v))


@torch.inference_mode()
def main():
    net = RegionalForecast()
    files = json.loads((HERE.parent / "reference_error_states/inputs.json").read_text())
    historical = pd.read_csv(PRIOR / "gaussian_windows.csv.gz").query("refit=='all'")
    orig_members = pd.read_csv(PRIOR / "native_windows.csv.gz")
    prior_point = pd.read_csv(PRIOR.parent / "reference_error_states/windows.csv.gz")
    new_point = pd.read_csv(OUT / "point-windows.csv.gz")
    maps = {
        "separable": "original_separable",
        "joint": "original_joint",
        "independent": "legacy_independent",
        "regional_scalar": "legacy_task",
    }
    geometry = []
    replay = []
    for role in ROLES:
        t = pd.read_csv(OUT / f"gaussian-{role}.csv.gz")
        m = pd.read_csv(OUT / f"members-{role}.csv.gz")
        d = data(role, True)
        ids = d["rows"]
        for r in pd.DataFrame(ids).drop_duplicates("file").itertuples():
            with h5py.File(RAW / r.file) as f:
                assert f["u"].shape == f["v"].shape and f["u"].shape[1:] == (64, 128)
                dt = np.diff(np.array(f["t"]).reshape(-1))
                assert np.max(abs(dt - 0.02)) < 4e-6
                geometry.append(
                    dict(
                        split=role,
                        file=r.file,
                        re=r.re,
                        fields=" ".join(f.keys()),
                        dt=float(np.median(dt)),
                        all_finite=bool(
                            np.isfinite(f["u"][r.origin : r.origin + 20]).all()
                            and np.isfinite(f["v"][r.origin : r.origin + 20]).all()
                        ),
                    )
                )
        for arm in ["separable", "six"]:
            net = RegionalForecast(arm)
            x = d["x"][:4].cuda()
            issued = net.issue(x)
            tab = t[(t.arm == "M3_" + arm)]
            for i, r in enumerate(ids[:4]):
                z = tab[(tab.file == r["file"]) & (tab.origin == r["origin"])]
                for j, c in enumerate(("u", "v")):
                    a = z[z.channel == c].set_index("query").reindex(NAMES)
                    for key in ("mu", "sd", "q05", "q95"):
                        val = issued["mean" if key == "mu" else key][i, j].cpu().numpy()
                        valid = a[key].notna()
                        diff = np.max(abs(val[valid] - a[key][valid]))
                        assert diff < 2e-6, (role, key, diff)
                        replay.append(
                            dict(
                                role=role,
                                file=r["file"],
                                origin=r["origin"],
                                arm=arm,
                                metric=key,
                                error=diff,
                            )
                        )
        if role == "additional":
            continue
        for old, new in maps.items():
            a = (
                historical[(historical.split == role) & (historical.arm == old)]
                .set_index(["file", "origin"])
                .sort_index()
            )
            b = (
                t[(t.channel == "u") & (t["query"] == "M_late") & (t.arm == new)]
                .set_index(["file", "origin"])
                .sort_index()
            )
            for k, v in [
                ("reg_crps", "crps"),
                ("reg_hit95", "upper"),
                ("reg_cov90", "cover"),
                ("reg_width90", "width"),
            ]:
                assert len(a) == len(b)
                delta = np.max(abs(a[k] - (1 - b[v] if v == "upper" else b[v])))
                assert delta < 2e-7, (old, k, delta)
        for n in (4, 32):
            a = (
                orig_members[
                    (orig_members.split == role)
                    & (orig_members.arm == "native_random")
                    & (orig_members.members == n)
                ]
                .set_index(["file", "origin"])
                .sort_index()
            )
            b = (
                m[
                    (m.channel == "u")
                    & (m["query"] == "M_late")
                    & (m.arm == "native")
                    & (m.members == n)
                ]
                .set_index(["file", "origin"])
                .sort_index()
            )
            assert len(a) == len(b) and np.max(abs(a.reg_crps - b.crps)) < 1e-6
        for arm in ["strong", "simple", "native", "linear"]:
            p = (
                prior_point[(prior_point.split == role) & (prior_point.arm == arm)]
                .groupby(["file", "origin"])
                .mse.mean()
                .sort_index()
            )
            v = (
                new_point[
                    (new_point.split == role)
                    & (new_point.base == arm)
                    & (new_point.arm == "base")
                ]
                .groupby(["file", "origin"])
                .mse.mean()
                .sort_index()
            )
            assert len(p) == len(v) and max(abs(p - v)) < 1e-8, (
                role,
                arm,
                max(abs(p - v)),
            )
    pd.DataFrame(geometry).to_csv(OUT / "geometry.csv", index=False)
    pd.DataFrame(replay).to_csv(OUT / "release-replay.csv", index=False)
    x = data("source_selection", True)["x"][:1].cuda()
    costs = {}
    for arm in ["separable", "joint", "six"]:
        net = RegionalForecast(arm)
        costs[arm + "_analytic_ms"] = timing(lambda: net.issue(x))
        z, v, _ = net.base(x)
        s = predict(net.risk, z, "risk").clamp_min(0.0002) * net.cal
        costs[arm + "_projection_ms"] = timing(lambda: net.projection(s))
        if arm == "six":
            continue
        samp = Sampler(net.p, arm)
        rng = torch.Generator(device="cuda").manual_seed(42)
        for n in [4, 32, 128]:
            costs[f"{arm}_sample_only_{n}_ms"] = timing(lambda: samp.draw(s, n, rng))
    costs["frozen_base_plus_direct_ms"] = timing(lambda: net.base(x))
    costs["center_ms"] = timing(lambda: center(z, net.coef))
    costs["scale_ms"] = timing(lambda: predict(net.risk, z, "risk"))
    h = (x - net.native.mean) / net.native.std
    for n in [4, 32]:
        costs[f"native_{n}_ms"] = timing(
            lambda: net.native.net.rollout(h.repeat(n, 1, 1, 1, 1), seed=42, sign=1)
        )
    costs["gpu"] = torch.cuda.get_device_name(0)
    costs["weights_bytes"] = {p.name: p.stat().st_size for p in OUT.glob("*.pt")}
    jsonout("costs.json", costs)
    jsonout(
        "provenance.json",
        dict(
            parent="3a26fa7b40dd250e32920b6a90ae5fed27d60062",
            weights={
                p.name: file_hash(p)
                for p in [
                    CHECKPOINT,
                    WEIGHTS / "direct_long_42_best.pt",
                    WEIGHTS / "simple_fit_42_best.pt",
                    WEIGHTS / "normalization.pt",
                    PRIOR / "law_all.pt",
                    PRIOR.parent / "full_field_context/risk_Lwide_42.pt",
                ]
            },
            releases={k: v["cache"] for k, v in files.items()},
            new_weights={p.name: file_hash(p) for p in OUT.glob("*.pt")},
            cohorts={
                k: len(set(r["file"] for r in v["rows"])) for k, v in files.items()
            },
            additional=10,
            old_central_4_laws_and_native_4_32=True,
            competitive_point_reconciled=True,
            max_live_discrepancy=float(pd.DataFrame(replay).error.max()),
            geometry_finite=all(r["all_finite"] for r in geometry),
        ),
    )
    print(
        "geometry/replay/old-law/competitive-point checks passed",
        len(geometry),
        len(replay),
        costs,
        flush=True,
    )


if __name__ == "__main__":
    main()
