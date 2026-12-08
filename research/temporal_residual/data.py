"""Reconstruct frozen DiPred forecasts from the original physical velocity files."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from research.corrector_simple_baseline.model import network
from research.simpleres_regression.model import delta
from research.structured_residual.core import Native, ROOT

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = ROOT / ".cache/temporal_residual"
RAW = Path(os.environ.get("DIPRED_DATA_ROOT", ROOT.parents[1] / "OLD/REALPDE/realpdebench-competition/data/train_real"))
SIMPLE = ROOT / "research/simpleres_regression/results"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def records():
    original = read(ROOT / "results/residual_dynamics/protocol.json")["records"]
    manifest = read(ROOT / "metadata/manifest.json")["files"]
    group = read(ROOT / "research/residual_20to20/protocol.json")["selection_re_group"]
    groups = dict(fit=[r for r in original["train"] if r["group"] != group],
                  validation=[r for r in original["train"] if r["group"] == group],
                  calibration=manifest["calibration"], test=manifest["test"])
    files = [r["file"] for rows in groups.values() for r in rows]
    assert len(files) == len(set(files))
    return groups


def simple(seed):
    path = SIMPLE / f"extended-distributed-{seed}.pt"
    assert sha(path) == read(SIMPLE/"extended-lock.json")["weights"][str(seed)]
    ck = torch.load(path, map_location="cuda")
    model = network("cuda").eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    return model, ck["kind"], ck["mean"], ck["scale"]


def correction(spec, h, b):
    model, kind, mu, sd = spec
    return delta(model, kind, h, b, mu, sd)


def field(src, start, count):
    x = np.stack([src[k][start:start+count, ::2, ::2] for k in ("u", "v")]).astype(np.float32)
    if x.shape != (2, count, 32, 64) or not np.isfinite(x).all():
        raise ValueError((src.filename, start, x.shape))
    return torch.from_numpy(x)


@torch.no_grad()
def prepare(role):
    if role == "test" and not (OUT/"lock.json").is_file():
        raise RuntimeError("Freeze the final comparison first")
    native = Native()
    ids, fields, bases = [], [], []
    for row in records()[role]:
        starts = np.linspace(0, row["frames"]-40, 29 if role == "fit" else 12).round().astype(int)
        with h5py.File(RAW/row["file"], "r") as src:
            windows = torch.stack([field(src, int(s), 40) for s in starts])
        h = windows[:, :, :20].contiguous()
        bases.extend(native(z.cuda()).cpu() for z in h.split(8))
        fields.append(windows)
        for s, x in zip(starts, windows):
            ids.append(dict(file=row["file"], group=row["group"], aoa=row["aoa"], start=int(s),
                            sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest()))
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{role}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save((torch.cat(fields), torch.cat(bases)), tmp)
    tmp.replace(path)
    write(OUT/f"source-{role}.json", dict(cases=ids, cache=sha(path), backbone=sha(ROOT/"reliability/checkpoints/current.pt")))
    print(role, len(ids), flush=True)


def panel(role):
    meta = read(OUT/f"source-{role}.json")
    path = CACHE/f"{role}.pt"
    x, b = torch.load(path, map_location="cuda")
    h, y = x.split(20, 2)
    return h.contiguous(), b, y.contiguous(), meta["cases"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("roles", nargs="+", choices=list(records()))
    for role in cli.parse_args().roles:
        prepare(role)
