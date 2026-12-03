"""Train the complete corrector with region-wise conflicts resolved in velocity space."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "future_gradient_conflicts"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
TILE = (8, 16)
GROUP_AXES = (1, 2, 4, 6)


def tiles(x):
    rows, cols = x.shape[-2:]
    height, width = TILE
    return x.reshape(*x.shape[:3], rows//height, height, cols//width, width)


def adjustment(local, future):
    """Remove the part of the local gradient that would increase the future loss."""
    d, g = tiles(local), tiles(future)
    dots = (d*g).sum(GROUP_AXES, keepdim=True)
    future_power = g.square().sum(GROUP_AXES, keepdim=True)
    weight = -dots.clamp_max(0)/future_power.clamp_min(1.e-30)
    return (weight*g).reshape_as(future), dots


def local_gradient(v, target, unit, reduction=1):
    # Derivative of the ordinary window loss, using its actual element and
    # unroll reductions. The target is only read during optimization.
    return 2*((v.detach()-target)/unit)/unit/(v.numel()*reduction)


class RouteLaterLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, velocity, local, arm, stats):
        ctx.save_for_backward(local)
        ctx.arm, ctx.stats = arm, stats
        return velocity

    @staticmethod
    def backward(ctx, future):
        local, = ctx.saved_tensors
        change, dots = adjustment(local, future)
        ctx.stats.append(torch.stack((
            (dots<0).float().mean(),
            change.norm()/local.norm().clamp_min(1.e-20),
            future.norm()/local.norm().clamp_min(1.e-20),
            change[:, :, 10:].square().sum()/change.square().sum().clamp_min(1.e-30))))
        if ctx.arm == "field":
            return future, None, None, None
        if ctx.arm == "shuffled":
            change = change.flip(2)
        return future+change, None, None, None


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = load(native, "independent", seed)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), tile=TILE, code=sha(Path(__file__)),
                  backbone=sha(CHECKPOINT), extra_label_calls=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    best, last, log = paths(seed, arm)
    offset, calls, seconds, curve = 0, 0, 0., []
    if last.is_file():
        saved = torch.load(last, map_location="cpu")
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, calls, seconds, curve = (saved[k] for k in ("step", "calls", "seconds", "curve"))
    cases = dev.cases(200, "dev")

    def evaluate(step, stats):
        model.eval()
        val = validation(model, native, dev, cases)
        model.train()
        if not curve or val["primary"] < min(row["primary"] for row in curve):
            atomic_save(dict(config=config, step=step, metric=val, model=model.state_dict()), best)
        curve.append(dict(step=step, calls=calls, seconds=seconds, **val, **stats))
        print(seed, arm, step, val, stats, flush=True)

    model.train()
    if not curve:
        evaluate(0, {})
    start = perf_counter()
    samples = []
    for step, (batch, burn) in enumerate(plan[offset:], offset+1):
        truth = source.load(batch, FRAMES*(burn+LEADS))
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        unit = ctx[1]
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        terms, route_stats = [], []
        for j in range(burn, burn+LEADS):
            issued, _ = release(model, native, ctx, h, FRAMES*j)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((issued-target)/unit).square().mean())
            if j+1 < burn+LEADS:
                current = local_gradient(issued, target, unit, LEADS)
                h = RouteLaterLoss.apply(issued, current, arm, route_stats)
        loss = torch.stack(terms).mean()
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        assert len(route_stats) == LEADS-1
        values = torch.stack(route_stats).mean(0).tolist()
        samples.append([loss.detach().item(), terms[-1].detach().item(), gradient.item(), *values])
        if step % 80 == 0:
            seconds += perf_counter()-start
            means = np.mean(samples, axis=0)
            evaluate(step, dict(zip(("train_loss", "train_last", "gradient", "conflict_fraction",
                                     "adjustment_to_local", "future_to_local", "adjustment_late_energy"), means)))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls, seconds=seconds,
                             curve=curve), last)
            pd.DataFrame(curve).to_csv(log, index=False)
            start = perf_counter()
            samples.clear()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "simple":
        return matched_simple(native, seed, arm, last)
    model, parent, size = load(native, "independent", seed)
    if arm == "parent":
        return model, dict(seed=seed, arm=arm, sha256=parent, size=size)
    best, end, _ = paths(seed, arm)
    state = torch.load(end, map_location="cpu")
    path = end if last else best
    chosen = state if last else torch.load(path, map_location="cpu")
    cfg = state["config"]
    assert cfg == chosen["config"] and cfg["parent"] == parent and state["step"] == STEPS
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["tile"] == TILE
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    seq = source.load(source.cases(40, "fit", seed)[:1], 40)
    prefix = seq[:, :, :FRAMES].contiguous()
    model, _, _ = load(native, "independent", seed)
    ctx = model.prepare(prefix)
    with Trajectory(native) as trace:
        parent, _ = trace.issue(model, ctx, prefix, 0)
        leaf = parent.detach().requires_grad_()
        child, _ = trace.issue(model, ctx, leaf, FRAMES)
        next_loss = ((child-seq[:, :, 2*FRAMES:3*FRAMES])/ctx[1]).square().mean()
        future, = torch.autograd.grad(next_loss, leaf)
    assert trace.calls == 8 and future.norm() > 0
    target = seq[:, :, FRAMES:2*FRAMES]
    local = local_gradient(parent, target, ctx[1])
    change, dots = adjustment(local, future)
    left = (tiles(local+change)*tiles(future)).sum(GROUP_AXES, keepdim=True)
    assert left.min() >= -1.e-6*max(float(dots.abs().max()), 1.e-20)
    assert (dots<0).any() and change.norm()>0
    report = []
    for arm in ("field", *LEARNERS):
        stats = []
        # Reuse one measured VJP in all routes. GPU sampler backward kernels
        # can accumulate overlapping stencil entries in a different order.
        velocity = parent.detach().requires_grad_()
        loss = ((velocity-target)/ctx[1]).square().mean()
        direct, = torch.autograd.grad(loss, velocity, retain_graph=True)
        torch.testing.assert_close(direct, local, atol=2.e-8, rtol=1.e-6)
        feedback = RouteLaterLoss.apply(velocity, local, arm, stats)
        torch.testing.assert_close(feedback, parent, atol=0, rtol=0)
        both, = torch.autograd.grad((loss, feedback), velocity, grad_outputs=(None, future))
        assert len(stats) == 1
        extra = change.flip(2) if arm == "shuffled" else change
        expected = direct+future if arm == "field" else direct+(future+extra)
        torch.testing.assert_close(both, expected, atol=3.e-7, rtol=2.e-6)
        report.append(dict(arm=arm, gradient_max_difference=float((both-expected).abs().max())))
    assert not any(p.requires_grad for p in native.net.parameters())
    finding = dict(frozen_native=True, identical_forward=True, two_window_calls=trace.calls, stages=trace.stages,
                   conflict_fraction=float((dots<0).float().mean()), change_norm=float(change.norm()),
                   min_projected_dot=float(left.min()), future_grad_norm=float(future.norm()), routes=report)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(finding, indent=2)+"\n")
    print(finding, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "audit", "train"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task in ("train", "all") else None
    for seed in args.seeds:
        if args.task in ("all", "audit"):
            audit(native, source, seed)
        if args.task in ("all", "train"):
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
