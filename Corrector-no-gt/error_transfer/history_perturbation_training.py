"""Expose closed-loop training to temporal errors derived from its own released correction."""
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
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS, STEPS, training_plan

TAG = "history_perturbation_training"
R = ROOT/"results"
ARMS = ("ordered","reversed")
AMPLITUDE = .5


def protocol(calibrated):
    if not calibrated:
        return TAG,AMPLITUDE
    source=R/f"{TAG}_source_calibration.json"
    calibration=json.loads(source.read_text())
    assert calibration["selection_data"]=="source only" and calibration["pilot_amplitude"]==AMPLITUDE
    return "history_perturbation_calibrated",float(calibration["selected_amplitude"])


def perturbation(issued,raw,arm,sign,amplitude=AMPLITUDE):
    correction = (issued-raw).detach()
    wave = correction-correction.mean(2,keepdim=True)
    timeline = wave if arm=="ordered" else wave.flip(2)
    return (amplitude*sign)*timeline


def exposures(seed):
    rng = np.random.default_rng(39540+seed)
    return list(zip(rng.integers(0,LEADS-1,STEPS).tolist(),rng.choice((-1,1),STEPS).tolist()))


def paths(seed,arm,tag=TAG):
    stem=f"{tag}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def fit(native,source,dev,seed,arm,tag=TAG,amplitude=AMPLITUDE):
    model,parent,_=load(native,"independent",seed)
    plan=training_plan(source,seed)
    pulses=exposures(seed)
    config=dict(seed=seed,arm=arm,parent=parent,steps=STEPS,unroll=LEADS,
                schedule=signature(plan),exposures=hashlib.sha256(json.dumps(pulses).encode()).hexdigest(),
                amplitude=amplitude,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
                parameters=sum(p.numel() for p in model.parameters()))
    equal=torch.load(reference("field",seed)[1],map_location="cpu")
    assert config["parent"]==equal["config"]["parent"] and config["schedule"]==equal["config"]["schedule"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1.e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    selected,resume,curve_path=paths(seed,arm,tag)
    offset,calls,elapsed,curve=0,0,0.,[]
    if resume.exists():
        state=torch.load(resume,map_location="cpu")
        assert state["config"]==config
        offset,calls,elapsed,curve=[state[k] for k in ("step","calls","seconds","curve")]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    cases=dev.cases(200,"dev")

    def record(step,field_stats):
        model.eval()
        metrics=validation(model,native,dev,cases)
        model.train()
        if not curve or metrics["primary"]<min(x["primary"] for x in curve):
            atomic_save(dict(config=config,step=step,metric=metrics,model=model.state_dict()),selected)
        curve.append(dict(step=step,calls=calls,seconds=elapsed,**metrics,**field_stats))
        print(seed,arm,step,metrics,flush=True)

    model.train()
    if offset==0:
        record(0,{})
    start=perf_counter()
    stats=[]
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        truth=source.load(rows,20*(burn+LEADS))
        h=truth[:,:,:20].contiguous()
        ctx=model.prepare(h)
        event,sign=pulses[step-1]
        with torch.no_grad():
            for j in range(burn):
                h,_=release(model,native,ctx,h,20*j)
        optimizer.zero_grad(set_to_none=True)
        train_field=h.new_zeros(())
        for i in range(LEADS):
            j=burn+i
            v,raw=release(model,native,ctx,h,20*j)
            label=truth[:,:,20*(j+1):20*(j+2)]
            error=((v-label)/ctx[1]).square().mean()
            train_field=train_field+error
            h=v
            if i==event:
                changed=perturbation(v,raw,arm,sign,amplitude)
                h=(v+changed).contiguous()
                energy=changed.square().mean()
                parent_error=(v.detach()-label).square().mean()
            if i==event+1:
                next_error=error
        objective=train_field/LEADS
        objective.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls+=4*len(rows)*(burn+LEADS)
        stats.append((objective.item(),g.item(),energy.item(),parent_error.item(),next_error.item()))
        if step%80==0:
            elapsed+=perf_counter()-start
            field,grad,power,base,child=np.mean(stats,axis=0)
            record(step,dict(train_field=field,grad=grad,pulse_energy=power,parent_error=base,child_loss=child))
            atomic_save(dict(config=config,step=step,calls=calls,seconds=elapsed,curve=curve,
                             model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            stats.clear()
            start=perf_counter()
    assert calls==equal["calls"]


def trained(native,seed,arm,last=False,tag=TAG):
    best,resume,_=paths(seed,arm,tag)
    picked,state=[torch.load(p,map_location="cpu") for p in (best,resume)]
    net,parent,_=load(native,"independent",seed)
    assert picked["config"]==state["config"] and state["step"]==STEPS
    assert picked["config"]["parent"]==parent and picked["config"]["backbone"]==sha(CHECKPOINT)
    assert picked["step"]==min(state["curve"],key=lambda x:x["primary"])["step"]
    net.load_state_dict(state["model"] if last else picked["model"])
    p=resume if last else best
    return net.eval(),dict(seed=seed,arm=arm,size=p.stat().st_size,sha256=sha(p),calls=state["calls"],
                          seconds=state["seconds"],steps=state["step"],selected=picked["step"],
                          schedule=state["config"]["schedule"],exposures=state["config"]["exposures"],
                          parameters=state["config"]["parameters"],amplitude=state["config"]["amplitude"])


def audit(native,source,seed,tag=TAG,amplitude=AMPLITUDE):
    sample=source.cases(40,"fit",seed)[0]
    truth=source.load([sample],40)
    initial=truth[:,:,:20].contiguous()
    net,_,_=load(native,"independent",seed)
    ctx=net.prepare(initial)
    traces=[]

    def observe(_,args):
        if len(traces)%4==0:
            assert args[0].count_nonzero()==0
        traces.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        first,raw=release(net,native,ctx,initial,0)
        losses=[]
        for arm in ARMS:
            pulse=perturbation(first,raw,arm,-1,amplitude)
            assert not pulse.requires_grad and float(pulse.abs().max())>0
            assert float(pulse.mean(2).abs().max())<1.e-7
            next_field,_=release(net,native,ctx,(first+pulse).contiguous(),20)
            g,=torch.autograd.grad((next_field-truth[:,:,40:60]).square().mean(),first)
            losses.append(dict(arm=arm,power=float(pulse.square().mean()),gradient=float(g.norm())))
    finally:
        hook.remove()
    assert traces==[99,66,33,0]*3
    assert all(v["gradient"]>0 for v in losses)
    assert abs(losses[0]["power"]-losses[1]["power"])<1.e-12
    assert all(not p.requires_grad for p in native.net.parameters())
    proof=dict(seed=seed,file=sample["file"],amplitude=amplitude,traces=traces,arms=losses)
    (R/f"{tag}_{seed}_audit.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--source-calibrated",action="store_true")
    a=p.parse_args()
    tag,amplitude=protocol(a.source_calibrated)
    native=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if a.task=="train" else None
    for seed in a.seeds:
        if a.task=="audit":
            audit(native,source,seed,tag,amplitude)
        else:
            for arm in ARMS:
                fit(native,source,dev,seed,arm,tag,amplitude)
