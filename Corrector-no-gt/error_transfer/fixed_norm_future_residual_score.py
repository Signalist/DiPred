"""Test whether equal-amplitude learned directions reduce real later-window errors."""
import argparse
import json

import pandas as pd
import torch
from torch.nn import functional as F

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .fixed_norm_future_residual import (AMPLITUDE, ARMS, FRAMES, LEARNERS, R, SPATIAL,
                                         TAG, direction, model_for)
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference

PULSES = (20, 80, 160)
AXES = (1, 2, 3, 4)
MODES = ("learned", "none", "reversed", "opposite", "oracle")
METRICS = ("current_mse", "next_mse", "paired_mse", "next_four_frame_mse")
PROBE_ARMS = ("ordered", "field")


def source_origins(data, seed):
    chosen = {}
    for row in data.cases(200, "fit", seed+821):
        chosen.setdefault(row["file"], row)
    assert len(chosen) == len(data.rows)
    return list(chosen.values())


@torch.no_grad()
def probe(native, data, role, seed, arm):
    model, meta = model_for(native, seed, arm, last=True)
    records, shapes = [], []
    cases = source_origins(data, seed) if role == "fit" else data.cases(200, "dev")
    with Trajectory(native) as trace:
        for batch in groups(cases, BATCH):
            truth = data.load(batch, 200)
            prefix = truth[:, :, :FRAMES].contiguous()
            h = prefix
            ctx = model.prepare(prefix)
            unit = ctx[0][1]
            repeat = model.prepare(prefix.repeat(len(MODES), 1, 1, 1, 1))
            keys = [dict(seed=seed, arm=arm, role=role, file=c["file"], condition=c["re"], origin=c["start"])
                    for c in batch]
            for t in range(0, 200, FRAMES):
                trace.stages.clear()
                raw, a, b, delta = model.components(native, ctx, h, t)
                assert trace.stages == [99, 66, 33, 0]
                dose = (delta/unit).square().mean(AXES).sqrt()
                torch.testing.assert_close(dose, torch.full_like(dose, AMPLITUDE), atol=1.e-6, rtol=2.e-5)
                release = (raw+a+(b+delta)).contiguous()
                h = release
                if t not in PULSES:
                    continue
                y = truth[:, :, t+FRAMES:t+2*FRAMES]
                y2 = truth[:, :, t+2*FRAMES:t+3*FRAMES]
                anchor = (raw+a+b).contiguous()
                with torch.enable_grad():
                    leaf = anchor.detach().requires_grad_()
                    child, _ = trace.issue(model, ctx, leaf, t+FRAMES)
                    ld = ((child-y2)/unit).square().mean()
                    downstream, = torch.autograd.grad(ld, leaf)
                coarse = F.avg_pool3d(downstream, (1, SPATIAL, SPATIAL))
                full = coarse.repeat_interleave(SPATIAL, 3).repeat_interleave(SPATIAL, 4)
                oracle = direction(-full, unit)
                grouped = (release, anchor, (raw+a+(b+delta.flip(2))).contiguous(),
                           (raw+a+(b-delta)).contiguous(), (raw+a+(b+oracle)).contiguous())
                branches, _ = trace.issue(model, repeat, torch.cat(grouped).contiguous(), t+FRAMES)
                power = delta.square().sum(AXES)
                alignment = (delta*oracle).sum(AXES)/(power*oracle.square().sum(AXES)).clamp_min(1.e-30).sqrt()
                mean_power = delta.mean(2, keepdim=True).expand_as(delta).square().sum(AXES)
                late_power = delta[:, :, 10:].square().sum(AXES)
                for key, values in zip(keys, torch.stack((dose, alignment, mean_power/power, late_power/power), 1).cpu().tolist()):
                    shapes.append(dict(**key, t=t, dose=values[0], cosine_with_next_improvement=values[1],
                                       mean_energy_fraction=values[2], late_energy_fraction=values[3]))
                for mode, current, child in zip(MODES, grouped, branches.split(len(batch))):
                    direct = (current-y).square().mean(AXES)
                    e = child-y2
                    following = e.square().mean(AXES)
                    four_frame = (e[:, :, 4:]-e[:, :, :-4]).square().mean(AXES)
                    values = torch.stack((direct, following, (direct+following)/2, four_frame), 1)
                    for key, row in zip(keys, values.cpu().tolist()):
                        records.append(dict(**key, t=t, mode=mode, **dict(zip(METRICS, row))))
        expected = len(cases)*4*(200//FRAMES+len(PULSES)*(1+len(MODES)))
        assert trace.calls == expected

    tag = f"{TAG}_{seed}_{role}_{arm}"
    budget = dict(role=role, seed=seed, arm=arm, cases=len(cases), checkpoint=meta["sha256"],
                  step=meta["selected"], sample_denoiser_calls=expected, times=PULSES, dose=AMPLITUDE,
                  deployment_extra_calls=0)
    (R/f"{tag}_probe_budget.json").write_text(json.dumps(budget, indent=2)+"\n")
    pd.DataFrame(shapes).to_csv(R/f"{tag}_probe_geometry.csv", index=False)
    table = pd.DataFrame(records)
    table.to_csv(R/f"{tag}_probe_files.csv.gz", index=False)
    windows = pd.concat((table.assign(window=table.t.astype(str)), table.assign(window="all")))
    paired = []
    for window, group in windows.groupby("window"):
        for metric in METRICS:
            values = group.groupby(["condition", "file", "mode"])[metric].mean().unstack("mode")
            for candidate, control in (("learned", "none"), ("learned", "reversed"),
                                       ("learned", "opposite"), ("oracle", "none")):
                q = (-values).assign(field_energy=values[control])
                paired.append(dict(seed=seed, arm=arm, role=role, window=window, metric=metric,
                                   candidate=candidate, control=control, **gain_difference(q, candidate, control)))
    final = pd.DataFrame(paired)
    final.to_csv(R/f"{tag}_probe_paired.csv", index=False)
    print(final.query('window=="all"').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "score", "summary", "probe", "runtime"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--roles", nargs="+", choices=("dev", "fit"), default=("dev", "fit"))
    args = p.parse_args()
    native, dev = Native(), Episodes("dipred", "dev")
    if args.task in ("all", "score"):
        for seed in args.seeds:
            score(native, dev, seed, TAG, LEARNERS, model_for)
    if args.task in ("all", "summary"):
        summarize(args.seeds, TAG, LEARNERS, model_for)
        controls(native, dev, args.seeds, tag=TAG, arms=ARMS, loader=model_for)
    if args.task in ("all", "probe"):
        for role in args.roles:
            data = dev if role == "dev" else Episodes("dipred", "fit")
            for seed in args.seeds:
                for arm in PROBE_ARMS:
                    probe(native, data, role, seed, arm)
    if args.task in ("all", "runtime"):
        for seed in args.seeds:
            runtime(native, dev, seed, TAG, LEARNERS, model_for)
