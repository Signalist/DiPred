"""Learn monotone temporal displacement of the complete released velocity field."""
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
from .monotone_time_warp import FRAMES, SHIFT, TILES, offset, render
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "output_time_registration"
R = ROOT / "results"
LEARNERS = ("ordered","tangent","smooth")
ARMS = (*LEARNERS,"field")
WIDTH = 15


def alter(base, shift, arm):
    if arm=="ordered":
        return render(base,shift,"warp")
    if arm=="field":
        return render(base,shift,"amplitude")
    if arm=="smooth":
        gap = torch.ones_like(shift)
        # A signed mixing strength keeps the zero-displacement initialization
        # and its trainable first derivative for this phase-free control.
        average = render(base,gap,"smooth")
        return base + (shift/SHIFT)*(average-base)
    return render(base,shift,arm)


class ReleaseRegistration(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core,self.arm = core,arm
        self.encode = nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1)
        self.mix = nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0))
        self.numeric = nn.Conv3d(WIDTH,8,1)
        self.clock = nn.Conv3d(WIDTH,1,1)
        for layer in (self.numeric,self.clock):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def prepare(self,prefix):
        core = self.core.prepare(prefix)
        center,unit = core[:2]
        return core,(prefix-center)/unit

    def fields(self,ctx,history,raw,a,b):
        center,unit = ctx[0][:2]
        x = torch.cat(((history-center)/unit,(raw-center)/unit,(a+b)/unit,ctx[1]),1)
        z = F.silu(self.mix(F.silu(self.encode(x.contiguous(memory_format=torch.channels_last_3d)))))
        values = self.numeric(z).transpose(1,2).flatten(0,1)
        density = F.pixel_shuffle(values,2).unflatten(0,(len(raw),FRAMES)).transpose(1,2)
        theta = self.clock(F.adaptive_avg_pool3d(z,TILES))
        d = offset(theta,raw.shape[-3:])
        return b+density*unit,d

    def issue(self,native,ctx,history,t):
        raw,a,b = self.core.issue(native,ctx[0],history,t)
        extra,d = self.fields(ctx,history,raw,a,b)
        base = raw+a+extra
        correction = alter(base,d,self.arm)-base
        return raw,a,extra+correction


def paths(seed,arm):
    name = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{name}.pt",ROOT/"weights"/f"{name}_resume.pt",R/f"{name}_curve.csv"


def build(native,seed,arm):
    core,digest,size = load(native,"independent",seed)
    if arm=="parent":
        return core,digest,size
    assert arm in ARMS
    return ReleaseRegistration(core,arm).cuda(),digest,size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  tiles=TILES, shift=SHIFT, code=sha(Path(__file__)), renderer=sha(Path(__file__).with_name("monotone_time_warp.py")),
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
        outlet = model.clock.weight.grad.norm()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        samples.append([loss.detach().item(), terms[-1].detach().item(), outlet.item(), gradient.item()])
        if step % 80 == 0:
            seconds += perf_counter()-start
            means = np.mean(samples, axis=0)
            evaluate(step, dict(zip(("train_loss", "train_last", "clock_gradient", "gradient"), means)))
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
    assert cfg["renderer"] == sha(Path(__file__).with_name("monotone_time_warp.py"))
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native,source,seed):
    seq=source.load(source.cases(40,"fit",seed)[:1],40)
    prefix=seq[:,:,:FRAMES].contiguous()
    model,_,_=build(native,seed,"ordered")
    parent,_,_=build(native,seed,"parent")
    ctx=model.prepare(prefix)
    with Trajectory(native) as trace:
        with torch.no_grad():
            expected,_=trace.issue(parent,parent.prepare(prefix),prefix,0)
        released,_=trace.issue(model,ctx,prefix,0)
        torch.testing.assert_close(expected,released,atol=2.e-7,rtol=2.e-6)
        predicted,_=trace.issue(model,ctx,released,FRAMES)
        loss=((predicted-seq[:,:,2*FRAMES:3*FRAMES])/ctx[0][1]).square().mean()
        grads=torch.autograd.grad(loss,(released,model.clock.weight,model.numeric.weight))
        assert len(trace.stages)==4 and trace.calls==12 and all(g.norm()>0 for g in grads)
        with torch.no_grad():
            base=seq[:,:,FRAMES:2*FRAMES]
            theta=base.new_full((1,1,*TILES),.3)
            drift=offset(theta,base.shape[-3:])
            assert (alter(base,drift,"ordered")-base).square().mean()>0
            for arm in ARMS:
                zero=alter(base,torch.zeros_like(drift),arm)
                torch.testing.assert_close(zero,base,atol=0,rtol=0)
    result=dict(first_release_difference=float((expected-released).abs().max()),
                history_gradient=float(grads[0].norm()),clock_gradient=float(grads[1].norm()),
                numeric_gradient=float(grads[2].norm()),stages=trace.stages,native_sample_calls=trace.calls,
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
