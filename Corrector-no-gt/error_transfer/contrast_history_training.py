"""Train on feedback perturbations along the matched heads' temporal correction contrast."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import paths as reference
from .boundary_supervision import release
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .history_perturbation_training import exposures
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS, STEPS, training_plan

TAG = "contrast_history_training"
R = ROOT/"results"
ARMS = ("contrast","reversed","own")


def centered(x):
    return x-x.mean(2,keepdim=True)


def direction(complete,simple,arm):
    """Keep energy fixed while replacing the phase or the correction direction."""
    delta = centered(complete-simple)
    if arm=="contrast":
        return delta
    if arm=="reversed":
        return delta.flip(2)
    if arm!="own":
        raise ValueError(arm)
    own = centered(complete)
    dims = (1,2,3,4)
    a = delta.square().sum(dims,keepdim=True)
    b = own.square().sum(dims,keepdim=True)
    # A constant correction may leave a nonzero subtraction roundoff after centering.
    # Use the shifted contrast when the own-wave norm is within that numerical floor.
    precision = torch.finfo(b.dtype)
    floor = (complete.square().sum(dims,keepdim=True)*(4*precision.eps)**2).clamp_min(precision.tiny)
    measurable = b>floor
    safe = torch.where(measurable,b,torch.ones_like(b))
    scaled = own*(a/safe).sqrt()
    return torch.where(measurable,scaled,delta.roll(1,2))


def matched_release(net,native,ctx,h,t,simple,simple_ctx):
    features = []

    def capture(_,args):
        features.append(args[0])

    hook = native.net.net.out.register_forward_pre_hook(capture)
    try:
        issued,raw = release(net,native,ctx,h,t)
    finally:
        hook.remove()
    assert len(features)==4 and features[-1].shape==(len(h),48,32,64)
    with torch.no_grad():
        ordinary = simple(simple_ctx,h.detach(),raw.detach(),t,features[-1].detach())
        complete = issued.detach()-raw.detach()
    return issued,complete,ordinary


def paths(seed,arm):
    p=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{p}.pt",ROOT/"weights"/f"{p}_resume.pt",R/f"{p}_curve.csv"


def fit(native,source,dev,seed,arm,simple,simple_parent):
    net,parent,_=load(native,"independent",seed)
    rows=training_plan(source,seed)
    pulses=exposures(seed)
    cfg=dict(seed=seed,arm=arm,parent=parent,simple=simple_parent,steps=STEPS,unroll=LEADS,
             parameters=sum(p.numel() for p in net.parameters()),code=sha(Path(__file__)),
             schedule=signature(rows),exposures=hashlib.sha256(json.dumps(pulses).encode()).hexdigest(),
             backbone=sha(CHECKPOINT),amplitude=1.)
    ordinary=torch.load(reference("field",seed)[1],map_location="cpu")
    assert ordinary["config"]["parent"]==parent and ordinary["config"]["schedule"]==cfg["schedule"]
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    best,last,curve_path=paths(seed,arm)
    offset,calls,extra,elapsed,curve=0,0,0,0.,[]
    if last.exists():
        saved=torch.load(last,map_location="cpu")
        assert saved["config"]==cfg
        offset,calls,extra,elapsed,curve=[saved[k] for k in ("step","calls","simple_calls","seconds","curve")]
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    cases=dev.cases(200,"dev")

    def select(step,stats):
        net.eval()
        m=validation(net,native,dev,cases)
        net.train()
        if not curve or m["primary"]<min(v["primary"] for v in curve):
            atomic_save(dict(config=cfg,step=step,model=net.state_dict(),metric=m),best)
        curve.append(dict(step=step,calls=calls,simple_calls=extra,seconds=elapsed,**m,**stats))
        print(seed,arm,step,m,flush=True)

    net.train()
    if offset==0:
        select(0,{})
    start=perf_counter()
    trace=[]
    for step,(batch,burn) in enumerate(rows[offset:],offset+1):
        seq=source.load(batch,20*(burn+LEADS))
        h=seq[:,:,:20].contiguous()
        ctx=net.prepare(h)
        ctl=simple.prepare(h)
        where,sign=pulses[step-1]
        with torch.no_grad():
            for j in range(burn):
                h,_=release(net,native,ctx,h,20*j)
        optimizer.zero_grad(set_to_none=True)
        field=h.new_zeros(())
        for i in range(LEADS):
            j=burn+i
            if i==where:
                v,a,b=matched_release(net,native,ctx,h,20*j,simple,ctl)
                impulse=sign*direction(a,b,arm)
                h=(v+impulse).contiguous()
                extra+=len(batch)
            else:
                v,_=release(net,native,ctx,h,20*j)
                h=v
            target=seq[:,:,20*(j+1):20*(j+2)]
            error=((v-target)/ctx[1]).square().mean()
            field=field+error
            if i==where:
                power=impulse.square().mean()
                base=(v.detach()-target).square().mean()
            if i==where+1:
                child=error
        value=field/LEADS
        value.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls+=4*len(batch)*(burn+LEADS)
        trace.append((value.item(),grad.item(),power.item(),base.item(),child.item()))
        if step%80==0:
            elapsed+=perf_counter()-start
            a,b,c,d,e=np.mean(trace,axis=0)
            select(step,dict(train_field=a,grad=b,pulse_energy=c,parent_error=d,child_loss=e))
            atomic_save(dict(config=cfg,step=step,calls=calls,simple_calls=extra,seconds=elapsed,curve=curve,
                             model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            trace.clear()
            start=perf_counter()
    assert calls==ordinary["calls"]
    assert extra==sum(len(batch) for batch,_ in rows)


def trained(native,seed,arm,last=False):
    selected,resume,_=paths(seed,arm)
    ck,state=[torch.load(p,map_location="cpu") for p in (selected,resume)]
    net,parent,_=load(native,"independent",seed)
    assert ck["config"]==state["config"] and state["step"]==STEPS
    assert ck["config"]["parent"]==parent and ck["config"]["backbone"]==sha(CHECKPOINT)
    assert ck["step"]==min(state["curve"],key=lambda v:v["primary"])["step"]
    net.load_state_dict(state["model"] if last else ck["model"])
    p=resume if last else selected
    return net.eval(),dict(seed=seed,arm=arm,size=p.stat().st_size,sha256=sha(p),calls=state["calls"],
                          steps=state["step"],selected=ck["step"],simple_calls=state["simple_calls"],
                          parameters=state["config"]["parameters"],schedule=state["config"]["schedule"],
                          exposures=state["config"]["exposures"],seconds=state["seconds"])


def audit(native,source,seed,simple,simple_parent):
    episode=source.cases(40,"fit",seed)[0]
    seq=source.load([episode],40)
    x=seq[:,:,:20].contiguous()
    net,parent,_=load(native,"independent",seed)
    ctx=net.prepare(x)
    trial=[]
    stages=[]

    def observe(_,args):
        if len(stages)%4==0:
            assert args[0].count_nonzero()==0
        stages.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        v,a,b=matched_release(net,native,ctx,x,0,simple,simple.prepare(x))
        for arm in ARMS:
            pulse=direction(a,b,arm)
            assert not pulse.requires_grad and float(pulse.mean(2).abs().max())<1.e-7
            second,_=release(net,native,ctx,(v+pulse).contiguous(),20)
            g,=torch.autograd.grad((second-seq[:,:,40:60]).square().mean(),v)
            trial.append(dict(arm=arm,power=float(pulse.square().mean()),gradient=float(g.norm())))
    finally:
        hook.remove()
    assert stages==[99,66,33,0]*4
    assert all(x["gradient"]>0 and x["power"]>0 for x in trial)
    np.testing.assert_allclose([x["power"] for x in trial],trial[0]["power"],rtol=2.e-6)
    proof=dict(seed=seed,file=episode["file"],stages=stages,parent=parent,simple=simple_parent,arms=trial)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    n=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if a.task=="train" else None
    for seed in a.seeds:
        simple,simple_parent,_=load(n,"matched_simple",seed)
        simple.requires_grad_(False)
        if a.task=="audit":
            audit(n,source,seed,simple,simple_parent)
        else:
            for arm in a.arms:
                fit(n,source,dev,seed,arm,simple,simple_parent)
