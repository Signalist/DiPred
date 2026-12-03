"""Measure the contribution of physical-time links in autonomous DiPred forecasts."""
import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import BATCH
from .data import Episodes, groups
from .delayed_history_score import controls
from .history_perturbation_score import runtime, score, summarize
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .temporal_difference_release import ARMS, FRAMES, LEARNERS, R, TAG, model_for

MODES = ("ordered", "none", "shuffled", "reversed")
PULSES = (20, 80, 160)
AXES = (1, 2, 3, 4)
METRICS = ("mse", "increment_mse", "four_frame_mse")


def measurements(velocity, target):
    error = velocity-target
    return torch.stack((error.square().mean(AXES),
                        (error[:, :, 1:]-error[:, :, :-1]).square().mean(AXES),
                        (error[:, :, 4:]-error[:, :, :-4]).square().mean(AXES)), dim=1)


@torch.inference_mode()
def probe(native, dev, seed):
    model, meta = model_for(native, seed, "ordered", last=True)
    rows = []
    cases = dev.cases(200, "dev")
    with Trajectory(native) as trace:
        for batch in groups(cases, BATCH):
            seq = dev.load(batch, 200)
            h = seq[:, :, :FRAMES].contiguous()
            ctx = model.prepare(h)
            child_ctx = model.prepare(h.repeat(len(MODES), 1, 1, 1, 1))
            keys = [dict(seed=seed, file=c["file"], condition=c["re"], origin=c["start"]) for c in batch]
            for t in range(0, 200, FRAMES):
                trace.stages.clear()
                raw, a, b = model.core.issue(native, ctx[0], h, t)
                assert trace.stages == [99, 66, 33, 0]
                z = model.inputs(ctx, h, raw, a+b)
                anchor = model.anchor(z.flatten(0, 1)).unflatten(0, z.shape[:2])
                ordered = model.edge_field(z, "ordered")
                variants = (ordered, torch.zeros_like(ordered), model.edge_field(z, "shuffled"), ordered.flip(1))
                outputs = [(raw+a+(b+model.unpack(anchor+edges, ctx[0][1]))).contiguous() for edges in variants]
                child_releases = child_natives = ()
                if t in PULSES:
                    child, child_raw = trace.issue(model, child_ctx, torch.cat(outputs).contiguous(), t+FRAMES)
                    child_releases, child_natives = child.split(len(batch)), child_raw.split(len(batch))
                y = seq[:, :, t+FRAMES:t+2*FRAMES]
                y2 = seq[:, :, t+2*FRAMES:t+3*FRAMES]
                phases = [("current", outputs, y)]
                if t in PULSES:
                    phases.extend((("next", child_releases, y2), ("next_native", child_natives, y2)))
                for scope, releases, target in phases:
                    for mode, velocity in zip(MODES, releases):
                        packed = torch.cat((measurements(velocity, target),
                                            (velocity-releases[0]).square().mean(AXES)[:, None]), dim=1)
                        for key, values in zip(keys, packed.cpu().tolist()):
                            rows.append(dict(**key, t=t, scope=scope, mode=mode,
                                             **dict(zip((*METRICS, "release_change_msq"), values))))
                h = outputs[0]
        expected = len(cases)*4*(200//FRAMES+len(PULSES)*len(MODES))
        assert trace.calls == expected

    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(dict(
        sample_denoiser_calls=expected, times=PULSES, cases=len(cases), mechanisms=MODES,
        checkpoint=meta["sha256"], step=meta["selected"], deployment_extra_calls=0), indent=2)+"\n")

    result = pd.DataFrame(rows)
    result.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz", index=False)
    windows = pd.concat((result.assign(window=result.t.astype(str)), result[result.t>=20].assign(window="later")))
    records = []
    for (scope, window), group in windows.groupby(["scope", "window"]):
        for metric in METRICS:
            tab = group.groupby(["condition", "file", "mode"])[metric].mean().unstack("mode")
            for control in MODES[1:]:
                values = (-tab).assign(field_energy=tab[control])
                records.append(dict(seed=seed, scope=scope, window=window, metric=metric, control=control,
                                    **gain_difference(values, "ordered", control)))
    final = pd.DataFrame(records)
    final.to_csv(R/f"{TAG}_{seed}_probe_paired.csv", index=False)
    print(final.query('window=="later"').round(6).to_string(index=False), flush=True)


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
