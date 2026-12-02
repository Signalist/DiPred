"""Read signed five-frame errors on the autonomous trajectory of a frozen two-pool release."""
import argparse
import hashlib
import json

import torch
from flow import CHECKPOINT, Native, sha
from .data import CACHE, Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .full_residual import draw

TAG = "residual_change"
STAGES = 4


def segments(field):
    return field.unflatten(2, (STAGES, 20 // STAGES)).mean(3)


def expand(field):
    return field.repeat_interleave(20 // STAGES, dim=2)


def observe(model, native, history):
    point = draw(native, history)
    normalized = [(v - native.mean) / native.std for v in (history, point)]
    base = point + SCALE * model(*normalized)
    h, p, q = (segments(v) for v in (history, point, base))
    x = torch.cat(((h-native.mean)/native.std, (p-h)/SCALE, (q-p)/SCALE,
                   (h-h.mean(2, keepdim=True))/SCALE), dim=1)
    return base.contiguous(), x


def cache_path(seed, role):
    return CACHE / f"{TAG}_{seed}_{role}.pt"


@torch.inference_mode()
def collect(seed, role, native):
    ds = Episodes("dipred", role)
    pool, digest = load("long_pool_fixed", seed, native)
    cases = ds.cases(200, role, seed)
    target = cache_path(seed, role)
    source = sha(ROOT/"residual_change_data.py")
    config = dict(seed=seed, role=role, backbone=sha(CHECKPOINT), pool=digest, source=source,
                  episodes=[(r["file"], r["start"], r["re"]) for r in cases], horizon=200, segment_frames=5)
    x_all, e_all, mse_all = [], [], []
    for rows in groups(cases, 4):
        seq = ds.load(rows, 200)
        h = seq[:, :, :20].contiguous()
        xx, ee, mm = [], [], []
        for t in range(0, 200, 20):
            q, x = observe(pool, native, h)
            error = (seq[:, :, 20+t:40+t] - q) / SCALE
            xx.append(x); ee.append(segments(error)); mm.append(error.square().mean((1,2,3,4)))
            h = q
        for out, block in ((x_all,xx), (e_all,ee), (mse_all,mm)):
            out.append(torch.stack(block,1).cpu())
    data = dict(config=config, x=torch.cat(x_all), e=torch.cat(e_all), mse=torch.cat(mse_all))
    assert data["x"].shape[:4] == (len(cases),10,8,4)
    atomic_save(data, target)
    manifest = dict(config, calls=len(cases)*10*4, cache_sha256=sha(target))
    (ROOT/"results"/f"{TAG}_{seed}_{role}_inputs.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(role, seed, len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42,7])
    args = p.parse_args()
    native = Native()
    for seed in args.seeds:
        for role in ("fit","dev"):
            collect(seed, role, native)
