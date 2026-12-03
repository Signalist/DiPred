"""Align a learned preview with the next single DiPred forecast in physical time."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import FoldedFrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "learned_forecast_revision"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled", "fixed")
ARMS = (*LEARNERS, "field")
FRAMES = 20
BLOCK = 5
PREVIEW_WIDTH = 12
READ_WIDTH = 10
AUXILIARY = .10


@dataclass
class Context:
    core: tuple
    prefix: torch.Tensor
    preview: Optional[torch.Tensor] = None
    reference: Optional[torch.Tensor] = None


def half_grid(z):
    return F.avg_pool3d(z, (1, 2, 2))


def groups_of_five(z):
    return F.avg_pool3d(z, (BLOCK, 1, 1))


def correction_preview(current, previous, arm):
    if previous is None:
        return None
    if arm == "fixed":
        return current
    if arm == "shuffled":
        return previous.flip(2)
    if arm == "field":
        return previous.mean(2, keepdim=True).expand_as(previous)
    return previous


class PreviewCorrector(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core, self.arm = core, arm
        self.forecast = nn.Sequential(nn.Conv2d(12, PREVIEW_WIDTH, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(PREVIEW_WIDTH, 8, 1))
        self.correct = nn.Sequential(nn.Conv3d(10, READ_WIDTH, 3, padding=1), nn.SiLU(),
                                     nn.Conv3d(READ_WIDTH, 8, 1))
        for net in (self.forecast, self.correct):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def prepare(self, prefix):
        ctx = self.core.prepare(prefix)
        center, unit = ctx[:2]
        return Context(ctx, half_grid((prefix-center)/unit))

    def fields(self, ctx, history, raw, a, b):
        center, unit = ctx.core[:2]
        p = half_grid((raw-center)/unit)
        h = half_grid((history-center)/unit)
        c = half_grid((a+b)/unit)
        return p, h, c, ctx.prefix

    def issue_preview(self, fields):
        p, h, c, init = fields
        last = (p+c)[:, :, -BLOCK:].mean(2)
        inputs = torch.cat((last, p[:, :, -BLOCK:].mean(2), (p+c).mean(2),
                            h[:, :, -BLOCK:].mean(2), h.mean(2), init.mean(2)), 1)
        readout = self.forecast(inputs).unflatten(1, (2, FRAMES//BLOCK))
        return last[:, :, None] + readout, last[:, :, None]

    def revise(self, ctx, fields, current, previous, arm):
        p = fields[0]
        used = correction_preview(current, previous, arm)
        if used is None:
            return torch.zeros_like(p).repeat_interleave(2, 3).repeat_interleave(2, 4)
        interpolated = F.interpolate(used, size=p.shape[-3:], mode="trilinear", align_corners=False)
        z = self.correct(torch.cat((*fields, interpolated-p), 1).contiguous(memory_format=torch.channels_last_3d))
        spatial = F.pixel_shuffle(z.transpose(1, 2).flatten(0, 1), 2)
        return spatial.unflatten(0, (len(p), FRAMES)).transpose(1, 2) * ctx.core[1]

    def issue(self, native, ctx, history, t):
        raw, a, b = self.core.issue(native, ctx.core, history, t)
        fields = self.fields(ctx, history, raw, a, b)
        current, reference = self.issue_preview(fields)
        correction = self.revise(ctx, fields, current, ctx.preview, self.arm)
        ctx.preview, ctx.reference = current, reference
        return raw, a, b+correction


def paths(seed, arm):
    name = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{name}.pt", ROOT/"weights"/f"{name}_resume.pt", R/f"{name}_curve.csv"


def build(native, seed, arm):
    model, digest, size = load(native, "independent", seed)
    if arm == "parent":
        return model, digest, size
    assert arm in ARMS
    return PreviewCorrector(model, arm).cuda(), digest, size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(seed=seed, arm=arm, parent=parent, schedule=signature(plan), block=BLOCK, auxiliary=AUXILIARY,
                  steps=STEPS, unroll=LEADS, parameters=sum(p.numel() for p in model.parameters()),
                  backbone=sha(CHECKPOINT), code=sha(Path(__file__)),
                  folded_source=sha(Path(__file__).with_name("downstream_residual.py")))
    best, last, curve_file = paths(seed, arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00003)
    offset, calls, seconds, curve = 0, 0, 0., []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        assert saved["config"] == config
        offset, calls, seconds, curve = (saved[k] for k in ("step","calls","seconds","curve"))
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        clock.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    cases = dev.cases(200,"dev")

    def assess(step, statistics):
        model.eval()
        rows = validation(model, native, dev, cases)
        model.train()
        if not curve or rows["primary"] < min(v["primary"] for v in curve):
            atomic_save(dict(config=config, model=model.state_dict(), step=step), best)
        curve.append(dict(step=step, calls=calls, seconds=seconds, **rows, **statistics))
        pd.DataFrame(curve).to_csv(curve_file, index=False)
        print(seed, arm, curve[-1], flush=True)

    if not curve:
        assess(0,{})
    traces = []
    tick = perf_counter()
    for step, (rows, burn) in enumerate(plan[offset:], offset+1):
        actual = source.load(rows, FRAMES*(burn+LEADS))
        h = actual[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        center, unit = ctx.core[:2]
        with torch.no_grad():
            for j in range(burn):
                raw,a,b = model.issue(native, ctx, h, FRAMES*j)
                h = (raw+a+b).contiguous()
        opt.zero_grad(set_to_none=True)
        terms, future = [], []
        for j in range(burn, burn+LEADS):
            raw,a,b = model.issue(native,ctx,h,FRAMES*j)
            h = (raw+a+b).contiguous()
            y = actual[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((h-y)/unit).square().mean())
            if j+1 < burn+LEADS:
                later = actual[:, :, FRAMES*(j+2):FRAMES*(j+3)]
                label = groups_of_five(half_grid((later-center)/unit))
                future.append((ctx.preview-label).square().mean())
        main_loss, forecast_loss = torch.stack(terms).mean(),torch.stack(future).mean()
        (main_loss + AUXILIARY*forecast_loss).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        clock.step()
        calls += 4*len(rows)*(burn+LEADS)
        traces.append(torch.stack((main_loss.detach(), forecast_loss.detach(), grad)))
        if step%80==0:
            seconds += perf_counter()-tick
            stats = torch.stack(traces).mean(0).tolist()
            traces.clear()
            assess(step,dict(zip(("train_current","train_preview","gradient_norm"),stats)))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                             scheduler=clock.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                             step=step, calls=calls, seconds=seconds, curve=curve),last)
            tick = perf_counter()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "simple":
        return matched_simple(native,seed,arm,last)
    model,parent,size = build(native,seed,arm)
    if arm=="parent":
        return model,dict(seed=seed,arm=arm,sha256=parent,size=size)
    best,end,_ = paths(seed,arm)
    state = torch.load(end,map_location="cpu",weights_only=False)
    path = end if last else best
    selected = state if last else torch.load(path,map_location="cpu",weights_only=False)
    cfg = state["config"]
    assert cfg == selected["config"] and state["step"] == STEPS and cfg["parent"] == parent
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["folded_source"] == sha(Path(__file__).with_name("downstream_residual.py"))
    if not last:
        assert selected["step"] == min(state["curve"],key=lambda row:row["primary"])["step"]
    model.load_state_dict(selected["model"])
    return model.eval(),dict(seed=seed,arm=arm,size=path.stat().st_size,sha256=sha(path),steps=STEPS,
                             selected=selected["step"],calls=state["calls"],exposures=0,seconds=state["seconds"],
                             schedule=cfg["schedule"],parameters=cfg["parameters"])


def audit(native,source,seed):
    series = torch.arange(4., device="cuda")[None,None,:,None,None]
    torch.testing.assert_close(correction_preview(series,series,"ordered"),series)
    torch.testing.assert_close(correction_preview(series,series,"shuffled"),series.flip(2))
    torch.testing.assert_close(correction_preview(series,series,"field"),series.mean(2,keepdim=True).expand_as(series))
    assert correction_preview(series,None,"ordered") is None
    model,_,_ = build(native,seed,"ordered")
    parent,_,_=build(native,seed,"parent")
    Z=source.load(source.cases(40,"fit",seed)[:1],40)
    h=Z[:,:,:FRAMES].contiguous()
    ctx=model.prepare(h)
    with Trajectory(native) as trace:
        with torch.no_grad():
            expected,_=trace.issue(parent,parent.prepare(h),h,0)
            clean,_=trace.issue(model,ctx,h,0)
            torch.testing.assert_close(expected,clean,atol=2.e-7,rtol=2.e-6)
            model.correct[-1].weight.normal_(std=.035)
        first,_=trace.issue(model,ctx,h,0)
        prior=ctx.preview
        second,_=trace.issue(model,ctx,first,FRAMES)
        grad=torch.autograd.grad(second.square().mean(),(first,prior,model.forecast[-1].weight))
        assert trace.calls==16 and all(g.norm()>0 for g in grad)
    result=dict(stages=trace.stages,native_frozen=not any(p.requires_grad for p in native.net.parameters()),
                calls=trace.calls, first_release_max_difference=float((expected-clean).abs().max()),
                history_gradient=float(grad[0].norm()),carried_preview_gradient=float(grad[1].norm()),
                preview_forecast_weights_gradient=float(grad[2].norm()),first_window_memory_empty=True)
    assert result["native_frozen"]
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","train","audit"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if args.task!="audit" else None
    for seed in args.seeds:
        if args.task in ("all","audit"):
            audit(native,source,seed)
        if args.task in ("all","train"):
            for arm in args.arms:
                fit(native,source,dev,seed,arm)
