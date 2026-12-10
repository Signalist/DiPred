"""Immutable upstream releases and ordered, whole-condition partitions."""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load, legal
from fit_state import load_split
from state_data import file_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = Path(os.getenv("DIPRED_REGION_CACHE", "/tmp/dipred-regional-transfer"))
CACHE.mkdir(exist_ok=True, parents=True)
CONFIG = json.loads((HERE / "protocol.json").read_text())
ROLES = ("source_selection", "development", "historical", "additional")


def jsonout(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def data(role, raw=False):
    if role == "additional":
        return torch.load(
            CACHE / ("additional-raw.pt" if raw else "additional.pt"),
            map_location="cpu",
        )
    return load_split(role) if raw else load(role)


def split(rows):
    return np.isin(pd.DataFrame(rows).re, CONFIG["fit_calibration_re"])


def groups(rows, keep):
    t = pd.DataFrame(rows)
    return list(t.loc[keep].groupby("file").groups.values())


def competitive_simple(x, b):
    from fit_state import restored
    from state_data import UNIT, OUT as STATE

    norm = json.loads((STATE / "cache.json").read_text())["normalization"]
    mu = torch.tensor(norm["mean"], device="cuda").reshape(1, 2, 1, 1, 1)
    sd = torch.tensor(norm["std"], device="cuda").reshape(1, 2, 1, 1, 1)
    m = restored("simple_fit", 42)
    with torch.inference_mode():
        return torch.cat(
            [
                v.cuda() + UNIT * m.encoder((h.cuda() - mu) / sd, (v.cuda() - mu) / sd)
                for h, v in zip(x.split(8), b.split(8))
            ]
        ).cpu()


def prepare_extra():
    import h5py
    from flow import RAW
    from state_data import Native, acquire, UNIT, unpack, digest
    from fit_state import restored, WEIGHTS, device
    from error_transfer.single_window_stage_linear_release import LinearStageRelease

    device()
    native = Native()
    direct = restored("direct_long", 42)
    norm = torch.load(WEIGHTS / "normalization.pt", map_location="cuda")
    lin = LinearStageRelease()
    manifest = pd.read_csv(HERE / "additional_files.csv")
    records = []
    batch = {k: [] for k in ["x", "y", "b", "simple", "linear", "v", "z"]}
    tickets = []
    for r in manifest.itertuples():
        path = RAW / r.file
        assert file_hash(path) == r.source_file_sha256
        with h5py.File(path) as f:
            assert float(f["re"][()]) == r.re and f["u"].shape == (r.frames, 64, 128)
            origins = np.linspace(0, r.frames - 40, 4).round().astype(int)

            def field(t):
                return np.stack(
                    [f[k][t : t + 20, ::2, ::2] for k in ("u", "v")]
                ).astype("float32")

            x = torch.from_numpy(np.stack([field(t) for t in origins])).cuda()
            b, feat, linear, calls = acquire(native, x, lin)
            v = b + UNIT * unpack(direct((feat - norm["mean"]) / norm["scale"])[0])
            z = legal(x, b, v)
            sp = competitive_simple(x, b)
            ids = [dict(file=r.file, origin=int(t), re=r.re) for t in origins]
            for j, meta in enumerate(ids):
                tickets.append(
                    dict(
                        **meta,
                        history=digest(x[j]),
                        raw=digest(b[j]),
                        strong=digest(v[j]),
                        simple=digest(sp[j]),
                        linear=digest(linear[j]),
                        denoiser_calls=calls // len(x),
                    )
                )
            y = torch.from_numpy(np.stack([field(t + 20) for t in origins]))
            for j, t in enumerate(tickets[-len(x) :]):
                t["target"] = digest(y[j])
            records.extend(ids)
            for k, val in [
                ("x", x),
                ("b", b),
                ("v", v),
                ("z", z),
                ("simple", sp),
                ("linear", linear),
                ("y", y),
            ]:
                batch[k].append(val.cpu())
    v = {k: torch.cat(a) for k, a in batch.items()}
    torch.save(
        dict(rows=records, z=v["z"], base=v["v"], e=v["y"] - v["v"]),
        CACHE / "additional.pt",
    )
    torch.save(
        dict(rows=records, **{k: v[k] for k in ["x", "b", "y", "simple", "linear"]}),
        CACHE / "additional-raw.pt",
    )
    pd.DataFrame(tickets).to_csv(OUT / "additional-issues.csv", index=False)
    print("additional locked releases", len(records))


if __name__ == "__main__":
    with torch.inference_mode():
        prepare_extra()
