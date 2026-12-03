"""Separate trajectory-dependent propagation from the downstream error it must correct."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .fixed_norm_future_residual import AMPLITUDE, SPATIAL, direction
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .parent_innovation_denoising_score import gain_difference

TAG = "feedback_factor_swap"
R = ROOT/"results"
FRAMES = 20
HORIZON = 200
PULSES = (20, 80, 160)
OFFSETS = (0, 4, 400, 404)
PAIRS = ("near", "far")
NEIGHBORS = ((1, 0, 3, 2), (2, 3, 0, 1))
MODES = ("none", "self", "child_mean", "child_wave", *(
    f"{distance}_{factor}" for distance in PAIRS for factor in ("error", "operator", "both", "common", "difference")))
AXES = (1, 2, 3, 4)
METRICS = ("current_mse", "next_mse", "next_native_mse", "next_wave_mse", "next_four_frame_mse")


def cases_for(data, role):
    """Each quartet contains two reciprocal short-gap and long-gap pairings."""
    if role == "dev":
        bases = {r["file"]: dict(r, start=0) for r in data.rows}
    else:
        bases = {}
        for row in data.cases(HORIZON+max(OFFSETS), "fit", 1457):
            bases.setdefault(row["file"], row)
    for row in bases.values():
        assert row["start"]+max(OFFSETS)+FRAMES+HORIZON <= data.arrays[row["file"]].shape[1]
    quartets = [[dict(r, start=r["start"]+o) for o in OFFSETS] for r in bases.values()]
    included = set(bases)
    omitted = sorted(set(r["file"] for r in data.rows)-included)
    return quartets, omitted


def projected(x):
    pooled = F.avg_pool3d(x, (1, SPATIAL, SPATIAL))
    return pooled.repeat_interleave(SPATIAL, 3).repeat_interleave(SPATIAL, 4)


def cosine(x, y):
    scale = (x.square().sum(AXES)*y.square().sum(AXES)).clamp_min(1.e-30).sqrt()
    return (x*y).sum(AXES)/scale


def directions(trace, model, ctx, parent, child_truth, t):
    """Return changes to the same parent field, swapping the child VJP factors."""
    peers = [torch.as_tensor(ix, device=parent.device) for ix in NEIGHBORS]
    for ix in peers:
        assert torch.equal(ix[ix], torch.arange(len(ix), device=ix.device))
    with torch.enable_grad():
        leaf = parent.detach().requires_grad_()
        child, _ = trace.issue(model, ctx, leaf, t+FRAMES)
        # A descent cotangent in physical output coordinates. The prefix
        # scale keeps the two errors comparable when forming the mean or difference.
        e = (child_truth-child.detach())/ctx[1]
        e_mean = e.mean(2, keepdim=True).expand_as(e)
        e_wave = e-e_mean
        covectors = (e, e_mean, e_wave, *(e[ix] for ix in peers))
        vjps = [torch.autograd.grad(child, leaf, grad_outputs=v, retain_graph=j+1<len(covectors))[0]
                for j,v in enumerate(covectors)]
    direct, mean, wave, *crossed = vjps
    # GPU sampler backward kernels can add overlapping terms in different
    # orders; test the relative norm rather than elementwise cancellation.
    linearity = (direct-mean-wave).square().sum(AXES).sqrt()/direct.square().sum(AXES).sqrt().clamp_min(1.e-30)
    assert linearity.max() < 3.e-4, linearity.tolist()
    vectors = [torch.zeros_like(parent), direct, mean, wave]
    for ix, cross in zip(peers, crossed):
        # Since each pairing is an involution, permuting J_i^T e_j
        # produces J_j^T e_i, with the same physical target on both rows.
        vectors.extend((cross, cross[ix], direct[ix], (direct+cross)*.5, (direct-cross)*.5))
    assert len(vectors)==len(MODES)
    geometry = dict(vjp_linearity_error=linearity)
    for label, ix in zip(PAIRS, peers):
        geometry[f"{label}_error_cosine"] = cosine(e, e[ix])
    geometry["child_mean_power_fraction"] = e_mean.square().sum(AXES)/e.square().sum(AXES)
    return [projected(v) for v in vectors], geometry


def metrics(current, native, corrected, y, z):
    err = corrected-z
    moving = err-err.mean(2, keepdim=True)
    delta = err[:, :, 4:]-err[:, :, :-4]
    return torch.stack(((current-y).square().mean(AXES), err.square().mean(AXES),
                        (native-z).square().mean(AXES), moving.square().mean(AXES),
                        delta.square().mean(AXES)), 1)


@torch.no_grad()
def evaluate(native, data, role, seed):
    model, weight, _ = load(native, "independent", seed)
    rows, shapes = [], []
    quartets, omitted = cases_for(data, role)
    with Trajectory(native) as trace:
        for batch in quartets:
            truth = data.load(batch, HORIZON)
            prefix = truth[:, :, :FRAMES].contiguous()
            ctx = model.prepare(prefix)
            h = prefix
            child_ctx = model.prepare(prefix.repeat(len(MODES), 1, 1, 1, 1))
            unit = ctx[1]
            keys = [dict(seed=seed, role=role, file=c["file"], condition=c["re"], origin=c["start"], offset=o)
                    for c,o in zip(batch, OFFSETS)]
            for t in range(0, HORIZON, FRAMES):
                h, _ = trace.issue(model, ctx, h, t)
                if t not in PULSES:
                    continue
                y = truth[:, :, t+FRAMES:t+2*FRAMES]
                z = truth[:, :, t+2*FRAMES:t+3*FRAMES]
                values, error_geometry = directions(trace, model, ctx, h, z, t)
                shifts = [direction(v, unit) for v in values]
                pack = torch.cat([h+s for s in shifts]).contiguous()
                next_fields, next_raw = trace.issue(model, child_ctx, pack, t+FRAMES)
                for mode, v, s, parent, raw, child in zip(MODES, values, shifts, pack.split(len(batch)),
                                                                  next_raw.split(len(batch)), next_fields.split(len(batch))):
                    g = torch.stack((cosine(v, values[1]), v.square().mean(AXES).sqrt(),
                                     (s/unit).square().mean(AXES).sqrt(), *error_geometry.values()), dim=1)
                    obs = metrics(parent, raw, child, y, z)
                    cols = ("direction_cosine", "direction_rms", "normalized_dose", *error_geometry)
                    for key, physical, shape in zip(keys, obs.cpu().tolist(), g.cpu().tolist()):
                        rows.append(dict(**key, t=t, mode=mode, **dict(zip(METRICS, physical))))
                        shapes.append(dict(**key, t=t, mode=mode, **dict(zip(cols, shape))))
        expected = len(quartets)*len(OFFSETS)*4*(HORIZON//FRAMES+len(PULSES)*(1+len(MODES)))
        assert trace.calls==expected
    stamp = f"{TAG}_{role}_{seed}"
    raw = pd.DataFrame(rows)
    geometry = pd.DataFrame(shapes)
    assert geometry.query('mode!="none"').normalized_dose.sub(AMPLITUDE).abs().max()<1.e-6
    raw.to_csv(R/f"{stamp}_files.csv.gz", index=False)
    geometry.to_csv(R/f"{stamp}_geometry.csv.gz", index=False)
    manifest = dict(seed=seed, role=role, files=len(quartets), omitted=omitted, offsets=OFFSETS, times=PULSES,
                    modes=MODES, amplitude=AMPLITUDE, spatial=SPATIAL, checkpoint=weight, backbone=sha(CHECKPOINT),
                    code=sha(Path(__file__)), sample_denoiser_calls=expected, deployment_extra_calls=0)
    (R/f"{stamp}_budget.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return raw, geometry


def summarize(rows, geometry):
    times = pd.concat((rows.assign(window="all"), rows.assign(window=rows.t.astype(str))))
    paired = []
    for (seed, role, when), subset in times.groupby(["seed", "role", "window"]):
        for metric in METRICS:
            values = subset.groupby(["condition", "file", "mode"])[metric].mean().unstack("mode")
            pairs = [(m, "none") for m in MODES[1:]]
            pairs.extend((f"{d}_operator", f"{d}_error") for d in PAIRS)
            for candidate, control in pairs:
                v = (-values).assign(field_energy=values[control])
                paired.append(dict(seed=seed, role=role, window=when, metric=metric,
                                   candidate=candidate, control=control, **gain_difference(v, candidate, control)))
    result = pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_paired.csv", index=False)
    means = geometry.groupby(["seed","role","mode","condition","file"]).mean(numeric_only=True)
    means = means.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
    means.to_csv(R/f"{TAG}_geometry.csv")
    print(result.query('window=="all" and metric=="next_mse"').round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roles", nargs="+", choices=("fit", "dev"), default=("dev", "fit"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42, 7))
    args = p.parse_args()
    native = Native()
    measurements, shapes = [], []
    for role in args.roles:
        data = Episodes("dipred", role)
        for seed in (args.seeds if role == "dev" else args.seeds[:1]):
            a,b = evaluate(native, data, role, seed)
            measurements.append(a)
            shapes.append(b)
    summarize(pd.concat(measurements), pd.concat(shapes))
