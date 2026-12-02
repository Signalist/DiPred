"""Read the last decoder map on the autonomous histories used for parent-state supervision."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from flow import CHECKPOINT, Native, sha
from .data import CACHE, ROOT, Episodes, groups
from .full_residual_train import atomic_save
from .matched_full_score import load
from .parent_innovation_denoising import BLOCK, SEEDS, WINDOWS, bundle_name, coarse, jump

TAG = "parent_direction_features"


def path(seed, role):
    return CACHE / f"{TAG}_{seed}_{role}.pt"


@torch.inference_mode()
def collect(native, seed, role, data):
    source = bundle_name(seed, role)
    expected = torch.load(source, map_location="cpu")
    cache = path(seed, role)
    if cache.exists():
        ready = torch.load(cache, map_location="cpu")
        assert ready["config"]["history_cache"] == sha(source)
        return dict(**ready["config"], sha256=sha(cache))
    model, digest, _ = load(native, "independent", seed)
    assert expected["config"]["parent"] == digest
    rows, snapshots, fields, previous_maps = [], [], [], []
    trajectory = data.cases(20*WINDOWS, role, seed)
    stages, decoder = [], []

    def stage(_, args):
        if not stages:
            assert args[0].count_nonzero() == 0
        stages.append(int(args[1][0]))

    def feature(_, args):
        value = args[0]
        assert value.shape[1:] == (48, 32, 64)
        if stages[-1] == 0:
            normalized = value * value.square().mean((2, 3), keepdim=True).clamp_min(1e-8).rsqrt()
            decoder.append(F.avg_pool2d(normalized, BLOCK))

    backbone = native.net.net
    hooks = (backbone.register_forward_pre_hook(stage), backbone.out.register_forward_pre_hook(feature))
    try:
        for batch in groups(trajectory, 4):
            truth = data.load(batch, 20*WINDOWS)
            h = truth[:, :, :20].contiguous()
            initial = model.prepare(h)
            for i in range(WINDOWS):
                t = i*20
                stages.clear()
                decoder.clear()
                raw, a, b = model.issue(native, initial, h, t)
                assert stages == [99, 66, 33, 0] and len(decoder) == 1
                if i:
                    rows.extend((r["file"], r["re"], r["start"], t) for r in batch)
                    snapshots.append(decoder[0].half().cpu())
                    previous_maps.append(previous.half().cpu())
                    fields.append(jump(coarse(h)).cpu())
                previous = decoder[0]
                h = (raw+(a+b)).contiguous()
    finally:
        for hook in hooks:
            hook.remove()
    assert rows == expected["rows"]
    observed = jump(expected["parent"])
    torch.testing.assert_close(torch.cat(fields), observed, atol=0, rtol=0)
    x = torch.cat(snapshots)
    assert x.shape == (len(rows), 48, 8, 16) and x.isfinite().all()
    cfg = dict(seed=seed, role=role, history_cache=sha(source), backbone=sha(CHECKPOINT),
               parent=digest, code=sha(Path(__file__)), cases=len(trajectory),
               calls=len(trajectory)*WINDOWS*4, stage=0)
    atomic_save(dict(config=cfg, feature=x, previous=torch.cat(previous_maps)), cache)
    print(cfg, flush=True)
    return dict(**cfg, sha256=sha(cache))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = p.parse_args()
    native = Native()
    manifest = []
    for role in ("fit", "dev"):
        data = Episodes("dipred", role)
        for seed in a.seeds:
            manifest.append(collect(native, seed, role, data))
        del data
    (ROOT/"results"/f"{TAG}_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
