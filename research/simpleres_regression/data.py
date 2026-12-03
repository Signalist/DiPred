"""Frozen DiPred physical windows and provenance."""
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from research.diffusion_ts.data import prepare, read_cache
from research.residual_20to20.data import digest, predict_native, roles
from research.structured_residual.core import Native, ROOT

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = ROOT / ".cache/simpleres-regression"
TS = ROOT / ".cache/diffusion-ts"
RAW = Path(os.getenv("DIPRED_DATA_ROOT", ROOT.parents[1] / "OLD/REALPDE/realpdebench-competition/data/train_real"))
CFG = json.loads((HERE / "protocol.json").read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def base_data(role):
    TS.mkdir(parents=True, exist_ok=True)
    prepare(RAW, TS, "cuda", role)
    return read_cache(TS, "cuda", role)


def subset(data, ids):
    return (*(x[ids] for x in data[:3]), [data[3][i] for i in ids])


def make(role, records, starts):
    path = CACHE / (role + ".pt")
    receipt = OUT / (role + "-sources.json")
    if not path.exists():
        native = Native()
        fields, cases = [], []
        for row in records:
            with h5py.File(RAW / row["file"]) as source:
                times = source["t"][:]
                positions = starts(row) if callable(starts) else starts
                for s in positions:
                    x = np.stack([source[k][s:s+40, ::2, ::2] for k in ("u","v")])
                    assert x.shape == (2,40,32,64) and np.isfinite(x).all()
                    cases.append(dict(row, start=int(s), dt=float(np.median(np.diff(times))),
                                      source_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
                    fields.append(torch.from_numpy(x).float())
        h, y = torch.stack(fields).cuda().split(20, 2)
        b = predict_native(native,h.contiguous())
        torch.save([v.cpu().contiguous() for v in (h,b,y)],path)
        save(receipt, dict(cases=cases, native=native.provenance(), cache_sha256=digest(path)))
    info = json.loads(receipt.read_text())
    assert digest(path) == info["cache_sha256"]
    return (*torch.load(path,map_location="cuda"), info["cases"])


def train_data():
    fit, val = (base_data(role) for role in ("fit","selection"))
    extra = make("extra", roles()["fit"], CFG["extra_starts"])
    complete = (*[torch.cat((x,y)) for x,y in zip(fit[:3],extra[:3])],fit[3]+extra[3])
    return complete, val


def confirm():
    manifest = json.loads((ROOT/"metadata/manifest.json").read_text())["files"]
    records = sorted(manifest["calibration"] + manifest["test"], key=lambda r: r["file"])
    known = {r["sha256_first200"] for v in roles().values() for r in v}
    assert not known.intersection(r["sha256_first200"] for r in records)
    result = make("confirmation",records,CFG["confirmation_starts"])
    receipt = OUT.parent/"references/cross_Re-cases.json"
    expected = [(r["file"],r["start"],r["slice_sha256"]) for r in json.loads(receipt.read_text())]
    physical = torch.cat([result[0], result[2]], dim=2).cpu().numpy()
    assert expected == [(r["file"],r["start"],hashlib.sha256(x.tobytes()).hexdigest())
                        for r,x in zip(result[3],physical)]
    return result


def ids_for(data, design):
    starts = set(CFG["original_starts"])
    files = sorted({r["file"] for r in data[3]})
    rng = np.random.default_rng(1983)
    groups = sorted({r["group"] for r in data[3]})
    queues = [list(rng.permutation(sorted(f for f in files if f.split("_")[0] == g))) for g in groups]
    order = [q[i] for i in range(max(map(len,queues))) for q in queues if i<len(q)]
    n = {"few3":20,"few6":20,"many3":40,"unseen":20}.get(design,len(files))
    allowed = set(order[n:] if design=="unseen" else order[:n])
    if design=="dense":
        starts.update(CFG["extra_starts"])
    if design=="few6":
        starts.update(CFG["extra_starts"][:3])
    return [i for i,r in enumerate(data[3]) if r["file"] in allowed and r["start"] in starts]
