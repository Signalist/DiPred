"""Evaluate autonomous rollouts and actual downstream effects of gradient conflicts."""
import argparse
import json

import pandas as pd
import torch
from torch.nn import functional as F

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .future_gradient_conflicts import (ARMS, FRAMES, LEARNERS, R, TAG, adjustment,
                                       local_gradient, model_for)
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference

PULSES = (20, 80, 160)
AXES = (1, 2, 3, 4)
MODES = ("base", "ordinary", "protect", "reverse", "current_only", "next_only", "reverse_next",
         "early_next", "late_next", "wave_next", "pooled_next")
AMPLITUDE = .03
METRICS = ("current_mse", "next_mse", "two_window_mse", "next_four_frame_mse")


def displacement(direction, unit):
    length = direction.square().mean(AXES, keepdim=True).clamp_min(1.e-30).sqrt()
    return -unit*AMPLITUDE*direction/length


def moments(local, future, change, dots):
    local_size = local.square().sum(AXES).sqrt()
    future_size = future.square().sum(AXES).sqrt()
    change_size = change.square().sum(AXES).sqrt()
    late_share = change[:, :, 10:].square().sum(AXES)/change_size.square().clamp_min(1.e-30)
    original_acute = (local*future).sum(AXES)/(local_size*future_size).clamp_min(1.e-30)
    conflict = (dots<0).float().flatten(1).mean(1)
    return torch.stack((conflict, original_acute, change_size/local_size.clamp_min(1.e-20), late_share), 1)


@torch.no_grad()
def probe(native, dev, seed):
    model, meta = model_for(native, seed, "parent")
    records, geometry = [], []
    cases = dev.cases(200, "dev")
    with Trajectory(native) as trace:
        for batch in groups(cases, BATCH):
            seq = dev.load(batch, 200)
            prefix = seq[:, :, :FRAMES].contiguous()
            h = prefix
            ctx = model.prepare(prefix)
            unit = ctx[1]
            branch_ctx = model.prepare(prefix.repeat(len(MODES), 1, 1, 1, 1))
            for t in range(0, 200, FRAMES):
                h, _ = trace.issue(model, ctx, h, t)
                if t not in PULSES:
                    continue
                y = seq[:, :, t+FRAMES:t+2*FRAMES]
                y2 = seq[:, :, t+2*FRAMES:t+3*FRAMES]
                with torch.enable_grad():
                    leaf = h.detach().requires_grad_()
                    future, _ = trace.issue(model, ctx, leaf, t+FRAMES)
                    future_loss = ((future-y2)/unit).square().mean()
                    downstream, = torch.autograd.grad(future_loss, leaf)
                local = local_gradient(h, y, unit)
                change, dots = adjustment(local, downstream)
                ordinary = local+downstream
                late = torch.arange(FRAMES, device=h.device).view(1, 1, -1, 1, 1) >= FRAMES//2
                pooled = F.avg_pool3d(downstream, (1, 2, 2)).repeat_interleave(2, 3).repeat_interleave(2, 4)
                directions = (ordinary, ordinary+change, ordinary+change.flip(2), local, downstream,
                              downstream.flip(2), downstream*~late, downstream*late,
                              downstream-downstream.mean(2, keepdim=True), pooled)
                steps = (torch.zeros_like(h), *(displacement(direction, unit) for direction in directions))
                for shift in steps[1:]:
                    expected = torch.ones_like(unit)*AMPLITUDE
                    torch.testing.assert_close((shift/unit).square().mean(AXES, keepdim=True).sqrt(), expected,
                                               atol=5.e-7, rtol=1.e-5)
                branch_histories = torch.cat([h+shift for shift in steps]).contiguous()
                branches, _ = trace.issue(model, branch_ctx, branch_histories, t+FRAMES)
                keys = [dict(seed=seed, file=c["file"], condition=c["re"], origin=c["start"], t=t) for c in batch]
                cols = ("conflict_fraction", "cosine", "adjustment_to_local", "adjustment_late_energy")
                for key, values in zip(keys, moments(local, downstream, change, dots).cpu().tolist()):
                    geometry.append(dict(**key, **dict(zip(cols, values))))
                for mode, parent, child in zip(MODES, branch_histories.split(len(batch)), branches.split(len(batch))):
                    direct = (parent-y).square().mean(AXES)
                    child_error = child-y2
                    following = child_error.square().mean(AXES)
                    increment = (child_error[:, :, 4:]-child_error[:, :, :-4]).square().mean(AXES)
                    values = torch.stack((direct, following, (direct+following)*.5, increment), 1)
                    for key, scores in zip(keys, values.cpu().tolist()):
                        records.append(dict(**key, mode=mode, **dict(zip(METRICS, scores))))
        expected = len(cases)*4*(200//FRAMES+len(PULSES)*(1+len(MODES)))
        assert trace.calls == expected

    budget = dict(cases=len(cases), sample_denoiser_calls=expected, times=PULSES, amplitude=AMPLITUDE,
                  initial_full_residual=meta["sha256"], deployment_extra_calls=0, phase="offline_diagnostic")
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(budget, indent=2)+"\n")
    pd.DataFrame(geometry).to_csv(R/f"{TAG}_{seed}_probe_gradient.csv", index=False)
    table = pd.DataFrame(records)
    table.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz", index=False)
    windows = pd.concat((table.assign(window=table.t.astype(str)), table.assign(window="all")))
    paired = []
    for window, group in windows.groupby("window"):
        for metric in METRICS:
            values = group.groupby(["condition", "file", "mode"])[metric].mean().unstack("mode")
            contrasts = [("protect", "ordinary"), ("protect", "reverse")]
            contrasts.extend((mode, "base") for mode in MODES[1:])
            contrasts.extend(("next_only", mode) for mode in MODES[4:] if mode != "next_only")
            for candidate, control in contrasts:
                compare = (-values).assign(field_energy=values[control])
                paired.append(dict(seed=seed, window=window, metric=metric, candidate=candidate, control=control,
                                   **gain_difference(compare, candidate, control)))
    detail = pd.DataFrame(paired)
    detail.to_csv(R/f"{TAG}_{seed}_probe_paired.csv", index=False)
    print(detail.query('window=="all"').round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "score", "summary", "probe", "runtime"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    args = p.parse_args()
    native, dev = Native(), Episodes("dipred", "dev")
    if args.task in ("all", "score"):
        for seed in args.seeds:
            score(native, dev, seed, TAG, LEARNERS, model_for)
    if args.task in ("all", "summary"):
        summarize(args.seeds, TAG, LEARNERS, model_for)
        controls(native, dev, args.seeds, tag=TAG, arms=ARMS, loader=model_for)
    if args.task in ("all", "probe"):
        for seed in args.seeds:
            probe(native, dev, seed)
    if args.task in ("all", "runtime"):
        for seed in args.seeds:
            runtime(native, dev, seed, TAG, LEARNERS, model_for)
