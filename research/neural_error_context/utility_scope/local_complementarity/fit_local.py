"""Train spatial-temporal controls with fixed work and physical-MSE supervision."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_probe import SampleWindows
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import COMPETENCE, HERE, MODES, initial_fraction, inputs, load_pool, sample_scale
from local_model import LocalResidual
from readout_data import FIT


SCREEN = HERE / "screen"


def data_step(pack, select, mode):
    x, h, combo, q, e, y = (pack[k][select] for k in ("x", "h", "combo", "native", "error", "y"))
    f, s = inputs(x, h, combo, q, e)
    return f, s, h, combo, y


def statistics(predicted, truth, h, alpha, pair, extra, state, loss, gradient):
    err = predicted - truth
    one = err.square().mean((0, 1, 3, 4))
    effective = predicted - h
    return dict(loss=float(loss), physical_mse=float(one.mean()), first=float(one[0]),
                early5=float(one[:5].mean()), late5=float(one[-5:].mean()),
                gradient=float(gradient), state_variance=float(state.float().var(dim=1).mean()),
                free_energy=float(extra.square().mean()), pair_energy=float(pair.square().mean()),
                alpha_mean=float(alpha.mean()), alpha_spatial_variance=float(alpha.var((-1, -2)).mean()),
                alpha_temporal_variance=float(alpha.var(2).mean()), correction_energy=float(effective.square().mean()),
                orientation=float((effective * (truth - h)).mean()))


def draw_schedule(frame, seed, source_balanced):
    if not source_balanced:
        cohort = SampleWindows(frame, np.arange(len(frame)), seed)
        return lambda: cohort.draw()[::4]
    measured = frame.domain.eq("source").to_numpy()
    source = SampleWindows(frame, np.flatnonzero(measured), seed)
    other = SampleWindows(frame, np.flatnonzero(~measured), seed + 109)
    return lambda: np.concatenate((source.draw()[::4][:3], other.draw()[::4][:3]))


def run_arm(root, pool, frame, provenance, mode, seed, steps, unit, source_balanced):
    torch.manual_seed(seed)
    fraction = initial_fraction()
    model = LocalResidual(mode, fraction, unit).cuda()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=.0015, weight_decay=.0005)
    sample = draw_schedule(frame, seed, source_balanced)
    domains = frame.domain.to_numpy()
    counts = Counter()
    hash_ = hashlib.sha256()
    trace = []
    for step in range(steps):
        idx = sample()
        counts.update(domains[idx])
        hash_.update(idx.tobytes())
        field, context, h, combo, y = data_step(pool, idx, mode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction, a, pair, free, state = model(field, context, h, combo)
        loss = ((prediction - y) / unit).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(trainable, 3.)
        opt.step()
        with torch.no_grad():
            trace.append(dict(step=step, **statistics(prediction, y, h, a, pair, free, state, loss, gradient)))
        if step == 0:
            assert trace[0]["free_energy"] == 0 and abs(trace[0]["alpha_mean"] - fraction) < .001
        if (step + 1) % 150 == 0:
            print(mode, seed, step + 1, round(trace[-1]["physical_mse"], 8), flush=True)
    assert mode == "pair_only" or trace[1]["free_energy"] > 0
    out = root / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{mode}.pt"
    torch.save(model.state_dict(), p)
    pd.DataFrame(trace).to_csv(out / f"{mode}_training.csv", index=False)
    p.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), data=provenance, arm=mode, seed=seed, weight=digest(p),
        trainable=sum(v.numel() for v in trainable), updates=steps, sampled_windows=len(frame),
        sampled_draws_sha=hash_.hexdigest(), centre_initialization=fraction, velocity_scale=unit,
        initial_fraction_record=digest(COMPETENCE), fit_native_calls=0, selected_with_validation=False,
        source_balanced=source_balanced, draw_counts_by_domain=dict(counts),
    ), indent=2) + "\n")


def load_model(root, seed, arm):
    path = root / str(seed) / f"{arm}.pt"
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["weight"] == digest(path) and info["arm"] == arm
    model = LocalResidual(arm, info["centre_initialization"], info["velocity_scale"]).cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == info["trainable"]
    return model, info


def main(args):
    device()
    native_defaults()
    pool, frame, provenance = load_pool(FIT)
    assert len(frame) == 2199
    unit = float(sample_scale(pool["x"]).median())
    assert unit > 3e-6
    for n in args.seeds:
        for arm in args.arms:
            run_arm(args.output, pool, frame, provenance, arm, n, args.steps, unit, args.source_balanced)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--arms", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--source-balanced", action="store_true")
    main(p.parse_args())
