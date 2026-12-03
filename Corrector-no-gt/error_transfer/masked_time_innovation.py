"""Measure signed errors exposed by temporal reconstruction on a single forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference
from .transport_split_score import METRICS, PULSES, measurements

TAG = "masked_time_innovation"
R = ROOT / "results"
FRAMES = 20
BATCH = 4
STEPS = 480
TRAIN_BATCH = 24
TARGET = 12
NEIGHBORS = ((-6, -4, -2, 2, 4, 6), (-12, -10, -8, -6, -4, -2))
ENCODERS = ("ordered", "unordered")
MODES = ("untouched", "ordered", "unordered", "linear", "reverse", "truth")
DOSE = .03
AXES = (1, 2, 3, 4)


class Bridge(nn.Module):
    def __init__(self, order):
        super().__init__()
        self.order = order
        self.net = nn.Sequential(
            nn.Conv2d(13, 20, 3, padding=1), nn.SiLU(),
            nn.Conv2d(20, 20, 3, padding=1), nn.SiLU(),
            nn.Conv2d(20, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, neighbors, past_only):
        bridge = torch.where(past_only[:, None, None, None],
                             neighbors[:, :, -1],
                             neighbors[:, :, 2:4].mean(2))
        centered = neighbors - bridge.unsqueeze(2)
        unit = centered.square().mean((1, 2, 3, 4), keepdim=True).clamp_min(.005**2).sqrt()
        centered = centered / unit
        if self.order == "unordered":
            order = centered.square().mean((1, 3, 4)).argsort(dim=1)
            centered = centered.gather(2, order[:, None, :, None, None].expand_as(centered))
        marker = past_only[:, None, None, None].expand_as(bridge[:, :1])
        features = torch.cat((centered.flatten(1, 2), marker), 1)
        return bridge + self.net(features) * unit.squeeze(2), bridge


def checkpoint(seed, mode):
    return ROOT / "weights" / f"{TAG}_{seed}_{mode}.pt"


def frames_at(seq, centers, past_only):
    offsets = torch.as_tensor(NEIGHBORS, device=seq.device)
    indices = centers[:, None] + offsets[past_only.long()]
    return seq.gather(2, indices[:, None, :, None, None].expand(-1, 2, -1, *seq.shape[-2:]))


def pooled(seq):
    return F.avg_pool3d(seq, (1, 2, 2))


def physical_batch(data, rows, past_only):
    seq = pooled(data.load(rows, 0))
    mask = torch.as_tensor(past_only, dtype=torch.bool, device=seq.device)
    centers = torch.full((len(rows),), TARGET, dtype=torch.long, device=seq.device)
    return frames_at(seq, centers, mask), mask, seq[:, :, TARGET]


def cases_for(data, rng):
    counts = {r["re"]: sum(s["re"] == r["re"] for s in data.rows) for r in data.rows}
    weights = np.array([1. / counts[r["re"]] for r in data.rows])
    for _ in range(STEPS):
        indices = rng.choice(len(data.rows), TRAIN_BATCH, p=weights / weights.sum())
        rows = []
        for i in indices:
            row = data.rows[i]
            n = data.arrays[row["file"]].shape[1]
            rows.append(dict(row, start=int(rng.integers(n - FRAMES + 1))))
        yield rows, rng.permutation(np.arange(TRAIN_BATCH) % 2)


@torch.inference_mode()
def physical_score(models, data, seed):
    records = []
    for row in data.rows:
        n = data.arrays[row["file"]].shape[1]
        rows = [dict(row, start=int(t)) for t in np.linspace(0, n - FRAMES, 24) for _ in range(2)]
        context, mask, target = physical_batch(data, rows, np.arange(len(rows)) % 2)
        values = {}
        for mode, net in models.items():
            guess, linear = net(context, mask)
            values[mode] = (guess - target).square().mean((1, 2, 3))
        values["linear"] = (linear - target).square().mean((1, 2, 3))
        for i, values_i in enumerate(torch.stack(tuple(values.values()), 1).tolist()):
            for mode, mse in zip(values, values_i):
                records.append(dict(seed=seed, file=row["file"], condition=row["re"], start=rows[i]["start"],
                                    context="left" if i % 2 else "two_sided", mode=mode, mse=mse))
    return pd.DataFrame(records)


def fit(source, dev, seed):
    models, training = {}, []
    for mode in ENCODERS:
        torch.manual_seed(seed)
        net = Bridge(mode).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.0016, weight_decay=1.e-5)
        clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00009)
        rng = np.random.default_rng(seed + 8012)
        meters = []
        for step, (rows, mask) in enumerate(cases_for(source, rng), 1):
            neighbors, use_past, target = physical_batch(source, rows, mask)
            pred, baseline = net(neighbors, use_past)
            scale = (neighbors - baseline.unsqueeze(2)).square().mean(AXES).clamp_min(.005**2)
            loss = ((pred - target).square().mean((1, 2, 3)) / scale).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            clock.step()
            meters.append(loss.detach())
            if step % 120 == 0:
                training.append(dict(seed=seed, mode=mode, step=step, loss=torch.stack(meters).mean().item()))
                meters.clear()
        config = dict(seed=seed, mode=mode, steps=STEPS, batch=TRAIN_BATCH, neighbors=NEIGHBORS,
                      code=sha(Path(__file__)), sample_denoiser_calls=0)
        atomic_save(dict(config=config, model=net.state_dict(), optimizer=opt.state_dict(),
                         scheduler=clock.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), source_rng=rng.bit_generator.state),
                    checkpoint(seed, mode))
        models[mode] = net.eval()
    pd.DataFrame(training).to_csv(R / f"{TAG}_{seed}_training.csv", index=False)
    report = physical_score(models, dev, seed)
    report.to_csv(R / f"{TAG}_{seed}_physical.csv.gz", index=False)
    print(report.groupby(["context", "mode"]).mse.mean().to_string(), flush=True)
    return models


def load_bridges(seed):
    result = {}
    for mode in ENCODERS:
        state = torch.load(checkpoint(seed, mode), map_location="cpu", weights_only=False)
        assert state["config"]["code"] == sha(Path(__file__))
        net = Bridge(mode).cuda()
        net.load_state_dict(state["model"])
        result[mode] = net.eval()
    return result


def innovations(models, history, issued):
    context = pooled(torch.cat((history, issued), dim=2))
    centers = torch.arange(FRAMES, 2 * FRAMES, device=issued.device).repeat(len(issued))
    past_only = centers + max(NEIGHBORS[0]) >= 2 * FRAMES
    expanded = context.repeat_interleave(FRAMES, dim=0)
    input_frames = frames_at(expanded, centers, past_only)
    feature = {}
    for mode, model in models.items():
        guess, linear = model(input_frames, past_only)
        feature[mode] = guess
    feature["linear"] = linear
    measured = context[:, :, FRAMES:]
    return {k: v.unflatten(0, (len(issued), FRAMES)).transpose(1, 2) - measured
            for k, v in feature.items()}


def rms(v):
    return v.square().mean(AXES, keepdim=True).sqrt()


def fixed_amplitude(v, unit):
    return (v * (DOSE * unit / rms(v).clamp_min(1.e-9))).repeat_interleave(2, 3).repeat_interleave(2, 4)


@torch.inference_mode()
def audit(models, seed):
    seq = torch.arange(2 * FRAMES, dtype=torch.float32, device="cuda")[None, None, :, None, None]
    seq = seq.expand(1, 2, 2 * FRAMES, 8, 8) / 32
    history, issued = seq.split(FRAMES, 2)
    before = innovations(models, history, issued)
    changed = issued.clone()
    lead, amount = 3, .125
    changed[:, :, lead] += amount
    after = innovations(models, history, changed)
    for mode in (*ENCODERS, "linear"):
        # Its own modified value changes the innovation by subtraction only.
        torch.testing.assert_close(after[mode][:, :, lead], before[mode][:, :, lead] - amount)
    unit = torch.full((1, 1, 1, 1, 1), .2, device="cuda")
    actual = rms(fixed_amplitude(before["ordered"], unit))
    torch.testing.assert_close(actual, unit * DOSE)
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(
        dict(center_excluded=True, dose_rms=float(actual.flatten()[0]), neighbors=NEIGHBORS), indent=2) + "\n")


@torch.inference_mode()
def evaluate(native, dev, models, seed):
    base, digest, _ = load(native, "independent", seed)
    cases = dev.cases(200, "dev")
    losses, features = [], []
    with Trajectory(native) as trajectory:
        for batch in groups(cases, BATCH):
            truth = dev.load(batch, 200)
            prefix = truth[:, :, :FRAMES].contiguous()
            context = base.prepare(prefix)
            paired_context = base.prepare(prefix.repeat(len(MODES), 1, 1, 1, 1))
            history = prefix
            for t in range(0, 200, FRAMES):
                issued, raw = trajectory.issue(base, context, history, t)
                if t in PULSES:
                    y = truth[:, :, t + FRAMES:t + 2 * FRAMES]
                    next_y = truth[:, :, t + 2 * FRAMES:t + 3 * FRAMES]
                    cues = innovations(models, history, issued)
                    raw_cues = innovations(models, history, raw)
                    target = pooled(y - issued)
                    readings = dict(untouched=torch.zeros_like(target), **cues,
                                    reverse=-cues["ordered"], truth=target)
                    releases = torch.cat([issued + fixed_amplitude(readings[k], context[1]) for k in MODES])
                    after, _ = trajectory.issue(base, paired_context, releases.contiguous(), t + FRAMES)
                    keys = [dict(seed=seed, t=t, file=c["file"], condition=c["re"], origin=c["start"])
                            for c in batch]
                    for lane, pack, next_target in (("current", releases, y), ("next", after, next_y)):
                        for mode, pred in zip(MODES, pack.split(len(batch))):
                            for key, measure in zip(keys, measurements(pred, next_target).tolist()):
                                losses.append(dict(**key, lane=lane, mode=mode, **dict(zip(METRICS, measure))))
                    for input_kind, signs, err in (("issued", cues, target), ("raw", raw_cues, pooled(y - raw))):
                        cut = FRAMES - max(NEIGHBORS[0])
                        for region, view in (("whole", slice(None)), ("two_sided", slice(cut)),
                                             ("left", slice(cut, FRAMES))):
                            e = err[:, :, view]
                            for mode, v in signs.items():
                                w = v[:, :, view]
                                dot = (w * e).mean(AXES, keepdim=True)
                                corr = (dot / (rms(e) * rms(w)).clamp_min(1.e-12)).flatten()
                                for key, values in zip(keys, torch.stack((corr, rms(w).flatten()), 1).tolist()):
                                    features.append(dict(**key, input=input_kind, mode=mode, region=region,
                                                         cosine=values[0], innovation_rms=values[1]))
                history = issued
    calls = len(cases) * 4 * (200 // FRAMES + len(PULSES) * len(MODES))
    assert trajectory.calls == calls
    report = pd.DataFrame(losses)
    report.to_csv(R / f"{TAG}_{seed}_files.csv.gz", index=False)
    geometry = pd.DataFrame(features)
    geometry.to_csv(R / f"{TAG}_{seed}_geometry.csv.gz", index=False)
    config = dict(seed=seed, base=digest, native=sha(CHECKPOINT), cases=len(cases), dose=DOSE,
                  modes=MODES, pulses=PULSES, sample_denoiser_calls=calls,
                  trained={mode: sha(checkpoint(seed, mode)) for mode in ENCODERS})
    (R / f"{TAG}_{seed}_budget.json").write_text(json.dumps(config, indent=2) + "\n")
    summarize(report, geometry, seed)


def summarize(report, geometry, seed):
    rows = []
    for (lane, window), part in pd.concat((report.assign(window="all"),
                                          report.assign(window=report.t.astype(str)))).groupby(["lane", "window"]):
        for metric in METRICS:
            data = part.groupby(["condition", "file", "mode"])[metric].mean().unstack("mode")
            for mode, control in (("ordered", "untouched"), ("ordered", "unordered"),
                                  ("ordered", "linear"), ("ordered", "reverse"),
                                  ("unordered", "untouched"), ("linear", "untouched"), ("truth", "untouched")):
                values = (-data).assign(field_energy=data[control])
                rows.append(dict(seed=seed, lane=lane, window=window, metric=metric, mode=mode, control=control,
                                 **gain_difference(values, mode, control)))
    paired = pd.DataFrame(rows)
    paired.to_csv(R / f"{TAG}_{seed}_paired.csv", index=False)
    print(paired.query('window == "all" and metric == "mse"').round(5).to_string(index=False), flush=True)
    summary = (geometry.groupby(["input", "region", "mode", "condition", "file"])[
        ["cosine", "innovation_rms"]].mean().groupby(level=[0, 1, 2, 3]).mean())
    summary.to_csv(R / f"{TAG}_{seed}_geometry_summary.csv")
    print(summary.groupby(level=[0, 1, 2]).mean().round(5).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("all", "fit", "evaluate"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dev = Episodes("dipred", "dev")
    if args.task in ("all", "fit"):
        trained = fit(Episodes("dipred", "fit"), dev, args.seed)
    if args.task in ("all", "evaluate"):
        models = trained if args.task == "all" else load_bridges(args.seed)
        audit(models, args.seed)
        evaluate(Native(), dev, models, args.seed)
