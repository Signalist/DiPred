"""Condition a full residual on local transit intervals within the same native path."""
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

TAG = "local_travel_time"
R = ROOT/"results"
LEARNERS = ("ordered","shuffled","fixed")
ARMS = (*LEARNERS,"field")
FRAMES = 20
PATCH = 4
PAST = 16
WIDTH = 14
INTERVALS = (1,4)
REFERENCE = .22
FLOOR = .065


def local_interval(timeline, rate, lag):
    """Read a past velocity at a fixed integrated local travel distance."""
    current = timeline[:, :, PAST:]
    half_rates = .5*(rate[:, :, 1:]+rate[:, :, :-1])
    integral = F.pad(half_rates.cumsum(2),(0,0,0,0,1,0))
    tau = integral[:, :, PAST:]
    goal = (tau-lag*REFERENCE).clamp_min(0.)
    # searchsorted indexes only the piecewise intervals. Interpolation weights
    # retain their gradients on the selected segment.
    bounds = integral[:,0].permute(0,2,3,1).contiguous()
    target = goal[:,0].permute(0,2,3,1).contiguous()
    right = torch.searchsorted(bounds,target).clamp(1,integral.size(2)-1).permute(0,3,1,2)[:,None]
    left = right-1
    lo = integral.gather(2,left)
    hi = integral.gather(2,right)
    fraction = (goal-lo)/(hi-lo).clamp_min(1.e-6)
    donor_l = timeline.gather(2,left.expand(-1,timeline.shape[1],-1,-1,-1))
    donor_r = timeline.gather(2,right.expand(-1,timeline.shape[1],-1,-1,-1))
    source = torch.lerp(donor_l,donor_r,fraction)
    time = torch.arange(PAST,timeline.size(2),device=timeline.device,dtype=timeline.dtype)[None,None,:,None,None]
    age = time-left.to(timeline.dtype)-fraction
    return (current-source)/lag, age


def observed_cues(raw,history,unit,arm):
    series = torch.cat((history[:, :, -PAST:],raw),2)
    local = F.avg_pool3d(series,(1,PATCH,PATCH))
    rate = F.avg_pool3d(series.square().sum(1,keepdim=True).clamp_min(FLOOR**2).sqrt(),(1,PATCH,PATCH))
    rate = rate.clamp_min(FLOOR)
    if arm=="shuffled":
        metric = rate.flip(-1)
    elif arm=="field":
        metric = rate.mean((3,4),keepdim=True).expand_as(rate)
    else:
        metric = rate
    fixed,actual = [], []
    for lag in INTERVALS:
        nominal = (local[:, :, PAST:]-local[:, :, PAST-lag:PAST-lag+FRAMES])/unit/lag
        fixed.append(nominal)
        if arm=="fixed":
            delta = nominal
            age = torch.full_like(rate[:,:,PAST:],lag)
        else:
            delta,age = local_interval(local,metric,lag)
            delta = delta/unit
        actual.extend((delta,age/lag-1))
    attributes = [rate[:,:,PAST:]/REFERENCE-1, rate[:,:,PAST:]/rate.mean((3,4),keepdim=True)[:,:,PAST:]-1]
    return torch.cat((*fixed,*attributes,*actual),1)


class TravelTimeResidual(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core,self.arm=core,arm
        self.encode=nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1)
        self.clock=nn.Conv3d(12,WIDTH,1)
        self.read=nn.Sequential(nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU(),
                                nn.Conv3d(WIDTH,8,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def prepare(self,prefix):
        ctx=self.core.prepare(prefix)
        center,unit=ctx[:2]
        return ctx,(prefix-center)/unit

    def context_fields(self,ctx,history,raw,a,b):
        center,unit=ctx[0][:2]
        values=torch.cat(((history-center)/unit,(raw-center)/unit,(a+b)/unit,ctx[1]),1)
        return self.encode(values.contiguous(memory_format=torch.channels_last_3d))

    def decode(self,ctx,trunk,cues):
        extra=self.clock(cues).repeat_interleave(2,3).repeat_interleave(2,4)
        values=self.read(F.silu(trunk+extra)).transpose(1,2).flatten(0,1)
        dense=F.pixel_shuffle(values,2).unflatten(0,(len(trunk),FRAMES)).transpose(1,2)
        return dense*ctx[0][1]

    def issue(self,native,ctx,history,t):
        raw,a,b=self.core.issue(native,ctx[0],history,t)
        features=self.context_fields(ctx,history,raw,a,b)
        cues=observed_cues(raw,history,ctx[0][1],self.arm)
        return raw,a,b+self.decode(ctx,features,cues)


def paths(seed,arm):
    stem=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def build(native,seed,arm):
    base,digest,size=load(native,"independent",seed)
    if arm=="parent":
        return base,digest,size
    assert arm in ARMS
    return TravelTimeResidual(base,arm).cuda(),digest,size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  intervals=INTERVALS, patch=PATCH, reference=REFERENCE, floor=FLOOR, past=PAST, code=sha(Path(__file__)),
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
    assert (cfg["intervals"], cfg["patch"], cfg["reference"], cfg["floor"], cfg["past"]) == (INTERVALS, PATCH, REFERENCE, FLOOR, PAST)
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native,source,seed):
    spindle=torch.arange(PAST+FRAMES,device="cuda",dtype=torch.float64)[None,None,:,None,None]
    material=torch.tensor([.5,1.,2.],device="cuda",dtype=torch.float64)[:,None,None,None,None]*REFERENCE
    rates=material.expand(-1,-1,PAST+FRAMES,1,1)
    waveform=spindle*rates
    for lag in INTERVALS:
        increment,age=local_interval(waveform,rates,lag)
        torch.testing.assert_close(increment,torch.full_like(increment,REFERENCE),atol=3.e-14,rtol=0)
        torch.testing.assert_close(age,lag*REFERENCE/material.expand_as(age),atol=3.e-14,rtol=0)
    seq=source.load(source.cases(40,"fit",seed)[:1],40)
    prefix=seq[:,:,:FRAMES].contiguous()
    model,_,_=build(native,seed,"ordered")
    parent,_,_=build(native,seed,"parent")
    ctx=model.prepare(prefix)
    with Trajectory(native) as trace:
        with torch.no_grad():
            expected,_=trace.issue(parent,parent.prepare(prefix),prefix,0)
            first,_=trace.issue(model,ctx,prefix,0)
            torch.testing.assert_close(expected,first,atol=2.e-7,rtol=2.e-6)
            model.read[-1].weight.normal_(std=.03)
        issued, raw=trace.issue(model,ctx,prefix,0)
        adapted=observed_cues(raw,prefix,ctx[0][1],"ordered")
        for arm in ARMS[1:]:
            f=observed_cues(raw,prefix,ctx[0][1],arm)
            torch.testing.assert_close(f[:,:6],adapted[:,:6],atol=0,rtol=0)
        child,_=trace.issue(model,ctx,issued,FRAMES)
        error=((child-seq[:,:,2*FRAMES:3*FRAMES])/ctx[0][1]).square().mean()
        input_gradient,clock_gradient=torch.autograd.grad(error,(issued,model.clock.weight))
        assert trace.calls==16 and input_gradient.norm()>0 and clock_gradient.norm()>0
    result=dict(linear_transit_identity=True,stages=trace.stages,native_calls=trace.calls,
                first_release_difference=float((first-expected).abs().max()),fixed_channels_identical=True,
                parent_gradient=float(input_gradient.norm()),clock_gradient=float(clock_gradient.norm()),
                native_frozen=not any(p.requires_grad for p in native.net.parameters()))
    assert result["native_frozen"]
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("all","audit","train"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=p.parse_args()
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if args.task in ("all","train") else None
    for seed in args.seeds:
        if args.task in ("all","audit"):
            audit(native,source,seed)
        if args.task in ("all","train"):
            for arm in args.arms:
                fit(native,source,dev,seed,arm)
