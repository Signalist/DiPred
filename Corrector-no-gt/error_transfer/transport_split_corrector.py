"""Read registered motion and residual shape changes from one native trajectory."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import FoldedFrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "transport_split_corrector"
R = ROOT/"results"
LEARNERS = ("ordered", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
LAGS = (1, 4)
PATCH = 4
WIDTH = 14
RIDGE = .035
EPSILON = 1.e-4
ORDER = tuple((7*i)%FRAMES for i in range(FRAMES))


def spatial_derivatives(v):
    # Replication keeps derivatives local at the physical boundary.
    p = F.pad(v, (1, 1, 1, 1, 0, 0), mode="replicate")
    dx = .5*(p[..., 1:-1, 2:]-p[..., 1:-1, :-2])
    dy = .5*(p[..., 2:, 1:-1]-p[..., :-2, 1:-1])
    return dx, dy


def patches(v):
    return F.avg_pool3d(v, (1, PATCH, PATCH))


def local_registration(change, dx, dy):
    """Solve v_new-v_old + d_x grad_x v + d_y grad_y v in each patch."""
    def sum_pooled(a):
        return patches(a.sum(1, keepdim=True))

    xx = sum_pooled(dx.square())
    xy = sum_pooled(dx*dy)
    yy = sum_pooled(dy.square())
    rhs_x = -sum_pooled(change*dx)
    rhs_y = -sum_pooled(change*dy)
    lam = RIDGE*(xx+yy)+EPSILON
    xx, yy = xx+lam, yy+lam
    det = xx*yy-xy.square()
    a = (yy*rhs_x-xy*rhs_y)/det
    b = (xx*rhs_y-xy*rhs_x)/det
    moving = -(patches(dx)*a+patches(dy)*b)
    remainder = patches(change)-moving
    return a, b, remainder, moving


def observed_fields(raw, history, unit, role, order=None):
    """Return a common lagged difference plus either geometry or velocity gradients."""
    current = raw/unit
    previous = history[:, :, -max(LAGS):]/unit
    timeline = torch.cat((previous, current), 2)
    differences, cues = [], []
    for lag in LAGS:
        first = max(LAGS)-lag
        before = timeline[:, :, first:first+FRAMES]
        change = current-before
        dx, dy = spatial_derivatives((current+before)*.5)
        differences.append(patches(change)/lag)
        if role=="field":
            cues.append(torch.cat((patches(dx), patches(dy)), 1))
        else:
            a, b, remainder, _ = local_registration(change, dx, dy)
            cues.append(torch.cat(((a/lag).tanh(), (b/lag).tanh(), remainder/lag), 1))
    geometry = torch.cat(cues, 1)
    if role=="shuffled":
        geometry = geometry.index_select(2, order)
    return torch.cat((*differences, geometry), 1)


class TransportSplit(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core, self.arm = core, arm
        self.encode = nn.Conv3d(8, WIDTH, 3, stride=(1, 2, 2), padding=1)
        self.geometry = nn.Conv3d(12, WIDTH, 1)
        self.read = nn.Sequential(nn.Conv3d(WIDTH, WIDTH, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
                                  nn.Conv3d(WIDTH, 8, 1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer("order", torch.tensor(ORDER), persistent=False)

    def prepare(self, initial):
        ctx = self.core.prepare(initial)
        center, unit = ctx[:2]
        return ctx, (initial-center)/unit

    def context_fields(self, ctx, history, raw, a, b):
        center, unit = ctx[0][:2]
        fields = torch.cat(((history-center)/unit, (raw-center)/unit, (a+b)/unit, ctx[1]), 1)
        return self.encode(fields.contiguous(memory_format=torch.channels_last_3d))

    def decode(self, ctx, trunk, geometry):
        fused = F.silu(trunk+self.geometry(geometry).repeat_interleave(2, 3).repeat_interleave(2, 4))
        values = self.read(fused).transpose(1, 2).flatten(0, 1)
        shapes = F.pixel_shuffle(values, 2).unflatten(0, (len(trunk), FRAMES)).transpose(1, 2)
        return shapes*ctx[0][1]

    def issue(self, native, context, history, t):
        raw, a, b = self.core.issue(native, context[0], history, t)
        fields = self.context_fields(context, history, raw, a, b)
        estimates = observed_fields(raw, history, context[0][1], self.arm, self.order)
        return raw, a, b+self.decode(context, fields, estimates)


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def build(native, seed, arm):
    base, checksum, size = load(native, "independent", seed)
    if arm=="parent":
        return base, checksum, size
    assert arm in ARMS
    return TransportSplit(base, arm).cuda(), checksum, size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  lags=LAGS, patch=PATCH, ridge=RIDGE, epsilon=EPSILON, order=ORDER, code=sha(Path(__file__)),
                  readout_source=sha(Path(__file__).with_name("downstream_residual.py")),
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
        unit = ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, FRAMES*j)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((h-target)/unit).square().mean())
        loss = torch.stack(terms).mean()
        loss.backward()
        outlet = model.read[-1].weight.grad.norm()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        samples.append([loss.detach().item(), terms[-1].detach().item(), outlet.item(), gradient.item()])
        if step % 80 == 0:
            seconds += perf_counter()-start
            means = np.mean(samples, axis=0)
            evaluate(step, dict(zip(("train_loss", "train_last", "branch_gradient", "gradient"), means)))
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
    model, parent, size = build(native, seed, arm)
    if arm == "parent":
        return model, dict(seed=seed, arm=arm, sha256=parent, size=size)
    best, end, _ = paths(seed, arm)
    state = torch.load(end, map_location="cpu")
    path = end if last else best
    chosen = state if last else torch.load(path, map_location="cpu")
    cfg = state["config"]
    assert cfg == chosen["config"] and cfg["parent"] == parent and state["step"] == STEPS
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["readout_source"] == sha(Path(__file__).with_name("downstream_residual.py"))
    assert (cfg["lags"], cfg["patch"], cfg["ridge"], cfg["epsilon"], cfg["order"]) == (LAGS, PATCH, RIDGE, EPSILON, ORDER)
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    rows, cols = torch.meshgrid(torch.arange(32, dtype=torch.float64, device="cuda"),
                                torch.arange(64, dtype=torch.float64, device="cuda"), indexing="ij")
    constant = torch.stack((.4*cols+.2*rows, -.3*cols+.5*rows), 0)[None, :, None]
    shift = torch.tensor((.6, -.35), dtype=torch.float64, device="cuda")
    dx, dy = spatial_derivatives(constant)
    older = constant+dx*shift[0]+dy*shift[1]
    change = constant-older
    a,b,remaining,moving = local_registration(change,dx,dy)
    torch.testing.assert_close(remaining+moving, patches(change), atol=1.e-14, rtol=1.e-14)
    collected = torch.cat((a,b), 1)[0,:,0,1:-1,1:-1].mean((1, 2))
    torch.testing.assert_close(collected, shift, atol=.055, rtol=.06)
    relative = float(remaining[...,1:-1,1:-1].square().sum()/patches(change)[...,1:-1,1:-1].square().sum())
    assert relative < .025

    seq = source.load(source.cases(40,"fit",seed)[:1],40)
    prefix = seq[:,:,:FRAMES].contiguous()
    model, _, _ = build(native,seed,"ordered")
    parent, _, _ = build(native,seed,"parent")
    ctx = model.prepare(prefix)
    with Trajectory(native) as trace:
        with torch.no_grad():
            expected, _ = trace.issue(parent,parent.prepare(prefix),prefix,0)
            first, _ = trace.issue(model,ctx,prefix,0)
            torch.testing.assert_close(expected,first,atol=2.e-7,rtol=2.e-6)
            model.read[-1].weight.normal_(std=.03)
        issued, raw = trace.issue(model,ctx,prefix,0)
        left = observed_fields(raw,prefix,ctx[0][1],"ordered")
        shuffled = observed_fields(raw,prefix,ctx[0][1],"shuffled",model.order)
        torch.testing.assert_close(left[:,:4],shuffled[:,:4],atol=0,rtol=0)
        torch.testing.assert_close(left[:,4:].index_select(2,model.order),shuffled[:,4:],atol=0,rtol=0)
        child, _ = trace.issue(model,ctx,issued,FRAMES)
        future = ((child-seq[:,:,2*FRAMES:3*FRAMES])/ctx[0][1]).square().mean()
        parent_gradient, read_gradient = torch.autograd.grad(future,(issued,model.geometry.weight))
        assert parent_gradient.norm()>0 and read_gradient.norm()>0 and trace.calls==16
    report = dict(target_shift=shift.tolist(), inferred_shift=collected.tolist(), remaining_energy_fraction=relative,
                  frozen_native=not any(p.requires_grad for p in native.net.parameters()),
                  first_release_max_difference=float((expected-first).abs().max()),
                  parent_gradient=float(parent_gradient.norm()), geometry_gradient=float(read_gradient.norm()),
                  stages=trace.stages, native_calls=trace.calls, matched_shuffling=True)
    assert report["frozen_native"]
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "audit", "train"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    native = Native()
    source = Episodes("dipred","fit")
    dev = Episodes("dipred","dev") if args.task in ("all","train") else None
    for seed in args.seeds:
        if args.task in ("all","audit"):
            audit(native,source,seed)
        if args.task in ("all","train"):
            for arm in args.arms:
                fit(native,source,dev,seed,arm)
