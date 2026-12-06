"""Fit matched causal readouts of local and cross-frame native consistency."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_probe import SampleWindows
from history_basis import XOnlyCenter, native_defaults
from joint_data import HERE, MODES, load_pool
from kinematics_data import device, digest
from learn_action import ActionHead
from readout_data import FIT, VALID


def batch(pool, ids, mode):
    context = pool["context"][ids].flatten(0, 1).float()
    local = torch.cat((pool["local"][ids], pool[mode][ids]), -1).flatten(0, 1).float()
    scale = pool["scale"][ids].repeat_interleave(2, 0)
    return context, local, scale


def energy(model, pool, ids, mode):
    coefficient, state = model(*batch(pool, ids, mode), 0)
    coef = coefficient.unflatten(0, (len(ids), 2))
    gram, target = (pool[k][ids] for k in ("gram", "target"))
    e = (coef[..., None, :] @ gram @ coef[..., None]).squeeze(-1).squeeze(-1).mean((3, 4))
    dot = (target * coef).sum(-1).mean((3, 4))
    return e - 2 * dot, e, dot, coef, state


def train(pool, data, identity, root, mode, seed, steps):
    torch.manual_seed(seed)
    dims = [pool["context"].shape[-1], pool["local"].shape[-1] + pool[mode].shape[-1]]
    model = ActionHead(*dims).cuda()
    scale = torch.quantile(pool["scale"].mean((1, 2)), .75).square().clamp_min(1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    sampler = SampleWindows(data, np.arange(len(data)), seed)
    record = []
    draws = hashlib.sha256()
    for i in range(steps):
        ix = sampler.draw()
        draws.update(ix.tobytes())
        diff, en, inner, coef, state = energy(model, pool, ix, mode)
        loss = diff.mean() / scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()
        with torch.no_grad():
            ms = diff + pool["risk"][ix]
            record.append(dict(step=i, physical_loss=float(ms.mean()), normalized_excess=float(loss),
                               first=float(ms[..., 0].mean()), early5=float(ms[..., :5].mean()),
                               late5=float(ms[..., -5:].mean()), correction_energy=float(en.mean()),
                               target_alignment=float(inner.mean()), gradient=float(grad),
                               hidden_variance=float(state.var(-1).mean()), coefficient_rms=float(coef.square().mean().sqrt()),
                               temporal_gradient=float(model.update.weight.grad.norm())))
        if i == 0:
            assert record[-1]["coefficient_rms"] == 0
        if (i + 1) % 150 == 0:
            print(mode, seed, i + 1, round(float(loss), 6), flush=True)
    assert max(r["temporal_gradient"] for r in record[1:6]) > 0
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    weight = folder / f"{mode}.pt"
    size = sum(x.numel() for x in model.parameters())
    torch.save(dict(dims=dims, state=model.state_dict(), params=size), weight)
    pd.DataFrame(record).to_csv(folder / f"{mode}_training.csv", index=False)
    weight.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), weight=digest(weight), arm=mode, updates=steps,
        seed=seed, sample_hash=draws.hexdigest(), windows=len(data), trainable=size,
        frozen_loss_scale=float(scale), fit=identity, validation_used=False, new_native_calls=0,
    ), indent=2) + "\n")


def load_model(root, seed, arm):
    path = root / str(seed) / f"{arm}.pt"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["weight"] == digest(path) and meta["arm"] == arm
    saved = torch.load(path, map_location="cpu")
    model = ActionHead(*saved["dims"]).cuda().eval()
    model.load_state_dict(saved["state"])
    assert sum(p.numel() for p in model.parameters()) == meta["trainable"]
    return model, meta


def run(root, seeds, arms, steps):
    device()
    native_defaults()
    rep = XOnlyCenter()
    train_pool, training, note = load_pool(FIT, rep)
    assert len(training) == 2199
    for seed in seeds:
        for arm in arms:
            train(train_pool, training, note, root, arm, seed, steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--arms", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    run(args.output, args.seeds, args.arms, args.steps)
