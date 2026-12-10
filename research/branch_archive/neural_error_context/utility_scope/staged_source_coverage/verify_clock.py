"""Verify exact common physical frames using the four registered training originals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset_v5 import ROOT
from external_data import read_window
from fit_dynamic import setup
from fit_phase import save, trusted
from fit_shear_transfer import banks
from kinematics_data import digest
from preflight_sim_source import load as cache_manifest, protected, read
from prepare_members import hash_array

from register_clock import OUT as REGISTRY
from fit_coverage import HERE

OUT = HERE / "next_clock_verified"


def forbidden_frames():
    _, old_rows, old_fit, held, _, _, stamp = banks()
    x_hash, y_hash = set(old_rows.input_sha256), set(old_rows.target_sha256)
    frame_hash = protected((old_fit["x"], old_fit["y"]))
    for rows, v in held:
        x_hash.update(rows.input_sha256)
        y_hash.update(rows.target_sha256)
        frame_hash.update(protected((v["x"], v["y"])))
    cache, opened = cache_manifest("replication")
    assert len({(row["domain"], row["file"]) for _, row in cache}) == 50
    for file, meta in cache:
        raw = read(file, meta)
        x_hash.update(hash_array(v.contiguous()) for v in raw["x"])
        y_hash.update(hash_array(v.contiguous()) for v in raw["y"])
        frame_hash.update(protected((raw["x"], raw["y"])))
    return x_hash, y_hash, frame_hash, dict(old=stamp, opened=opened)


def run():
    setup()
    trusted(REGISTRY, "registered.csv")
    table = pd.read_csv(REGISTRY / "registered.csv")
    book = json.loads((ROOT / "reservation.json").read_text())["panels"]["sim_fit"]
    sources = {r["file"]: r for r in book if r["domain"] == "numerical_cylinder" and r["file"] in set(table.file)}
    deny_x, deny_y, deny_frames, identity = forbidden_frames()
    report = []
    for file, p in table.groupby("file"):
        src = sources[file]
        by_rate = {}
        for rate, r in p.groupby("rate"):
            item = {**src, "stride": src["stride"]*rate, "dt": src["dt"]*rate}
            r = r.sort_values("boundary_rank")
            v, time = read_window(item, r.origin.to_list())
            by_rate[rate] = v
            for a, uv, t in zip(r.itertuples(), v, time):
                x, y = uv[:, :20].contiguous(), uv[:, 20:].contiguous()
                xh, yh = hash_array(x), hash_array(y)
                present = protected((x[None], y[None])).intersection(deny_frames)
                assert xh not in deny_x and yh not in deny_y and not present
                assert float(a.dt) == item["dt"]
                report.append(dict(file=file, rate=rate, origin=a.origin, boundary_rank=a.boundary_rank,
                                   raw_boundary=a.raw_boundary, time_last_observed=t+19*a.dt, dt=a.dt,
                                   input_sha256=xh, target_sha256=yh, last_sha256=hash_array(x[:, -1].contiguous()),
                                   protected_windows=0, protected_frames=len(present)))
        fine, coarse = by_rate[1], by_rate[2]
        assert torch.equal(fine[:, :, 19], coarse[:, :, 19])
        assert torch.equal(fine[:, :, 21::2], coarse[:, :, 20:30])
    rows = pd.DataFrame(report)
    for _, g in rows.groupby(["file","boundary_rank"]):
        assert g.last_sha256.nunique() == 1
        np.testing.assert_allclose(g.time_last_observed.iloc[0], g.time_last_observed.iloc[1], rtol=0, atol=2e-5)
    OUT.mkdir(exist_ok=True)
    rows.to_csv(OUT / "alignment.csv", index=False)
    save(OUT, code=digest(Path(__file__)), registration=digest(REGISTRY / "receipt.json"), data=identity,
         training_originals=len(sources), paired_boundaries=len(rows)//2, matched_future_leads_per_pair=10,
         new_native_denoises=0, new_confirmation_opened=0)
    print(len(rows)//2, "exact shared last observations and 10 exact common physical targets per pair")


if __name__ == "__main__":
    run()
