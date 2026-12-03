"""Supervise signed temporal directions and the complementary velocity residual."""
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
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import FoldedFrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "phase_residual_supervision"
R = ROOT / "results"
LEARNERS = ("ordered", "plain", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
REGIONS = (4, 4, 8)
BLOCK = (5, 8, 8)
WIDTH = 15
MAX_COEFFICIENT = 2.
FLOOR = .015**2
AUX_DIRECTION = .08
AUX_NUMERIC = .10


def tile_average(v):
    return F.avg_pool3d(v, BLOCK).mean(1,keepdim=True)


def expand(z):
    for axis, count in zip((2,3,4),BLOCK):
        z = z.repeat_interleave(count,axis)
    return z


def block_center(v):
    x = v.unflatten(2,(REGIONS[0],BLOCK[0]))
    return (x-x.mean(3,keepdim=True)).flatten(2,3)


def remove_amplitude(phase, amplitude):
    projected = tile_average(phase*amplitude)/tile_average(amplitude.square()).clamp_min(1.e-12)
    return phase-expand(projected)*amplitude


def scale_like(q, energy):
    scale = (energy.clamp_min(1.e-12)/tile_average(q.square()).clamp_min(1.e-12)).sqrt()
    return q*expand(scale*(energy>1.e-12))


def direction_basis(v, arm):
    """Real temporal slope, or a phase-free/misaligned control with the same tile energy."""
    amplitude = block_center(v)
    padded = F.pad(v,(0,0,0,0,1,1),mode="replicate")
    derivative = block_center(.5*(padded[:,:,2:]-padded[:,:,:-2]))
    phase = remove_amplitude(derivative,amplitude)
    if arm == "field":
        return scale_like(amplitude,tile_average(phase.square()))
    if arm == "shuffled":
        wrong = phase.unflatten(2,(REGIONS[0],BLOCK[0])).flip(3).flatten(2,3)
        return scale_like(remove_amplitude(wrong,amplitude),tile_average(phase.square()))
    return phase


def decomposition(measured_residual,basis):
    energy = tile_average(basis.square())
    dots = tile_average(basis*measured_residual)
    coefficient = (dots/(energy+FLOOR)).clamp(-MAX_COEFFICIENT,MAX_COEFFICIENT)
    complementary = measured_residual-expand(coefficient)*basis
    confidence = energy/(energy+FLOOR)
    return coefficient, complementary, confidence


class ProjectedResidual(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core,self.arm=core,arm
        self.encode=nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1)
        self.mix=nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0))
        self.numeric=nn.Conv3d(WIDTH,8,1)
        self.direction=nn.Conv3d(WIDTH,1,1)
        for head in (self.numeric,self.direction):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def prepare(self,prefix):
        z=self.core.prepare(prefix)
        center,unit=z[:2]
        return z,(prefix-center)/unit

    def parts(self,ctx,history,raw,a,b):
        center,unit=ctx[0][:2]
        base=(raw+a+b-center)/unit
        x=torch.cat(((history-center)/unit,(raw-center)/unit,(a+b)/unit,ctx[1]),1)
        z=F.silu(self.mix(F.silu(self.encode(x.contiguous(memory_format=torch.channels_last_3d)))))
        coefficients=MAX_COEFFICIENT*self.direction(F.adaptive_avg_pool3d(z,REGIONS)).tanh()
        numeric=self.numeric(z).transpose(1,2).flatten(0,1)
        dense=F.pixel_shuffle(numeric,2).unflatten(0,(len(raw),FRAMES)).transpose(1,2)
        return base,dense,coefficients,direction_basis(base,self.arm)

    def issue_components(self,native,ctx,history,t):
        raw,a,b=self.core.issue(native,ctx[0],history,t)
        base,numeric,coeff,basis=self.parts(ctx,history,raw,a,b)
        delta=expand(coeff)*basis
        return raw,a,b+(numeric+delta)*ctx[0][1], (base,numeric,coeff,basis)

    def issue(self,native,ctx,history,t):
        raw,a,b,_=self.issue_components(native,ctx,history,t)
        return raw,a,b


def paths(seed,arm):
    name=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{name}.pt",ROOT/"weights"/f"{name}_resume.pt",R/f"{name}_curve.csv"


def build(native,seed,arm):
    base,digest,size=load(native,"independent",seed)
    if arm=="parent":
        return base,digest,size
    assert arm in ARMS
    return ProjectedResidual(base,arm).cuda(),digest,size


def fit(native,source,dev,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model,parent,_=build(native,seed,arm)
    plan=plan_for(source,seed)
    cfg=dict(seed=seed,arm=arm,parent=parent,schedule=signature(plan),steps=STEPS,unroll=LEADS,
             parameters=sum(p.numel() for p in model.parameters()),code=sha(Path(__file__)),backbone=sha(CHECKPOINT),
             readout_source=sha(Path(__file__).with_name("downstream_residual.py")),
             regions=REGIONS,block=BLOCK,extra_label_calls=0)
    best,last,curve_file=paths(seed,arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=1.e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    offset,calls,seconds,curve=0,0,0.,[]
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=False)
        assert state["config"]==cfg
        offset,calls,seconds,curve=(state[k] for k in ("step","calls","seconds","curve"))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    cases=dev.cases(200,"dev")

    def assess(step,info):
        model.eval()
        result=validation(model,native,dev,cases)
        model.train()
        if not curve or result["primary"]<min(row["primary"] for row in curve):
            atomic_save(dict(config=cfg,model=model.state_dict(),step=step),best)
        curve.append(dict(step=step,calls=calls,seconds=seconds,**result,**info))
        pd.DataFrame(curve).to_csv(curve_file,index=False)
        print(seed,arm,curve[-1],flush=True)

    if not curve:
        assess(0,{})
    lines=[]
    tick=perf_counter()
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        sequence=source.load(rows,FRAMES*(burn+LEADS))
        h=sequence[:,:,:FRAMES].contiguous()
        ctx=model.prepare(h)
        center,unit=ctx[0][:2]
        with torch.no_grad():
            for j in range(burn):
                raw,a,b=model.issue(native,ctx,h,FRAMES*j)
                h=(raw+a+b).contiguous()
        opt.zero_grad(set_to_none=True)
        fields,coefs,numerics=[],[],[]
        for j in range(burn,burn+LEADS):
            raw,a,b,(base,remainder,coef,basis)=model.issue_components(native,ctx,h,FRAMES*j)
            h=(raw+a+b).contiguous()
            target=sequence[:,:,FRAMES*(j+1):FRAMES*(j+2)]
            fields.append(((h-target)/unit).square().mean())
            with torch.no_grad():
                error=(target-center)/unit-base
                label,numeric,weight=decomposition(error,basis)
            coefs.append(((coef-label).square()*weight).mean())
            numerics.append((remainder-numeric).square().mean())
        actual=torch.stack(fields).mean()
        coefficient_loss=torch.stack(coefs).mean()
        numeric_loss=torch.stack(numerics).mean()
        loss=actual if arm=="plain" else actual+AUX_DIRECTION*coefficient_loss+AUX_NUMERIC*numeric_loss
        loss.backward()
        direction_gradient=model.direction.weight.grad.norm()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls+=4*len(rows)*(burn+LEADS)
        lines.append(torch.stack((actual.detach(),coefficient_loss.detach(),numeric_loss.detach(),direction_gradient,norm)))
        if step%80==0:
            seconds+=perf_counter()-tick
            stats=torch.stack(lines).mean(0).tolist()
            lines.clear()
            assess(step,dict(zip(("train_mse","coefficient_loss","complement_loss","direction_gradient","gradient"),stats)))
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=lr.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                             step=step,calls=calls,seconds=seconds,curve=curve),last)
            tick=perf_counter()


def model_for(native,seed,arm,last=False,tag=TAG):
    assert tag==TAG
    if arm=="simple":
        return matched_simple(native,seed,arm,last)
    model,parent,size=build(native,seed,arm)
    if arm=="parent":
        return model,dict(seed=seed,arm=arm,sha256=parent,size=size)
    best,end,_=paths(seed,arm)
    latest=torch.load(end,map_location="cpu",weights_only=False)
    path=end if last else best
    state=latest if last else torch.load(path,map_location="cpu",weights_only=False)
    cfg=state["config"]
    assert cfg==latest["config"] and latest["step"]==STEPS and cfg["parent"]==parent and cfg["backbone"]==sha(CHECKPOINT)
    assert cfg["code"]==sha(Path(__file__)) and cfg["readout_source"]==sha(Path(__file__).with_name("downstream_residual.py"))
    if not last:
        assert state["step"]==min(latest["curve"],key=lambda row:row["primary"])["step"]
    model.load_state_dict(state["model"])
    return model.eval(),dict(seed=seed,arm=arm,size=path.stat().st_size,sha256=sha(path),steps=STEPS,
                             selected=state["step"],calls=latest["calls"],exposures=0,seconds=latest["seconds"],
                             schedule=cfg["schedule"],parameters=cfg["parameters"])


def audit(native,source,seed):
    torch.manual_seed(seed)
    trial=torch.randn(1,2,FRAMES,32,64,device="cuda",dtype=torch.float64)
    phase=direction_basis(trial,"ordered")
    amplitude=block_center(trial)
    torch.testing.assert_close(tile_average(phase*amplitude),torch.zeros_like(tile_average(phase)),atol=1.e-12,rtol=0)
    for arm in ("field","shuffled"):
        controlled=direction_basis(trial,arm)
        torch.testing.assert_close(tile_average(controlled.square()),tile_average(phase.square()),rtol=1.e-11,atol=1.e-12)
        constant=torch.zeros_like(trial,requires_grad=True)
        derivative,=torch.autograd.grad(direction_basis(constant,arm).sum(),(constant,))
        assert derivative.isfinite().all()
    target=.7*phase+torch.ones_like(phase)
    coef,rest,_=decomposition(target,phase)
    torch.testing.assert_close(rest+expand(coef)*phase,target)
    assert (coef-.7).abs().max()<.005
    y=source.load(source.cases(40,"fit",seed)[:1],40)
    prefix=y[:,:,:FRAMES].contiguous()
    model,_,_=build(native,seed,"ordered")
    parent,_,_=build(native,seed,"parent")
    ctx=model.prepare(prefix)
    with Trajectory(native) as trace:
        expected,_=trace.issue(parent,parent.prepare(prefix),prefix,0)
        first,_=trace.issue(model,ctx,prefix,0)
        torch.testing.assert_close(expected,first,atol=2.e-7,rtol=2.e-6)
        next_frame,_=trace.issue(model,ctx,first,FRAMES)
        grads=torch.autograd.grad(((next_frame-y[:,:,2*FRAMES:3*FRAMES])/ctx[0][1]).square().mean(),
                                  (first,model.direction.weight,model.numeric.weight))
        assert trace.calls==12 and all(g.norm()>0 for g in grads)
    info=dict(direction_amplitude_orthogonal=True,control_tile_energy=True,constant_support_gradients=True,
              components_recombine=True,stages=trace.stages,
              calls=trace.calls,first_difference=float((first-expected).abs().max()),
              history_gradient=float(grads[0].norm()),phase_gradient=float(grads[1].norm()),
              numeric_gradient=float(grads[2].norm()),native_frozen=not any(p.requires_grad for p in native.net.parameters()))
    assert info["native_frozen"]
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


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
