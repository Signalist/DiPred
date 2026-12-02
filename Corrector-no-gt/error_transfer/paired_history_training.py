"""Train opposite histories at the same physical time with a shared measured future."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .contrast_history_training import direction, matched_release
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .history_perturbation_training import exposures
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS, STEPS, training_plan

TAG = "paired_history_training"
R = ROOT/"results"
LEARNERS = ("contrast","reversed","paired")
ARMS = (*LEARNERS,"field","simple")
EXTRA_FRACTION = .10


def calibration():
    source = R/"contrast_history_training_probe_summary.csv"
    rows = pd.read_csv(source).query(
        'seed==42 and role=="fit" and learner=="field" and intervention=="contrast"'
        ' and pulse_at=="all" and condition=="equal_Re"'
    )
    assert len(rows)==1
    row = rows.iloc[0]
    ratio = float(row.released_response/row.mse)
    assert 0<ratio<1
    return dict(source=source.name,sha256=sha(source),role="fit",probe_seed=42,
                source_response_over_mse=ratio,desired_extra_fraction=EXTRA_FRACTION,
                response_weight=1+EXTRA_FRACTION/ratio)


def terms(pair,y,scale):
    a,b = pair.chunk(2,dim=0)
    midpoint = (.5*(a+b)-y)/scale
    half_response = (.5*(a-b))/scale
    return midpoint.square().mean(),half_response.square().mean()


def wave(issued,complete,ordinary,arm,sign):
    if arm in ("field","simple"):
        return torch.zeros_like(issued)
    return sign*direction(complete,ordinary,"reversed" if arm=="reversed" else "contrast")


def paths(seed,arm):
    p = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{p}.pt",ROOT/"weights"/f"{p}_resume.pt",R/f"{p}_curve.csv"


def fit(native,source,dev,seed,arm,reference,reference_sha,anchor):
    start_arm = "matched_simple" if arm=="simple" else "independent"
    net,parent,_ = load(native,start_arm,seed)
    plan = training_plan(source,seed)
    pulses = exposures(seed)
    weight = anchor["response_weight"] if arm in ("contrast","reversed") else 1.
    config = dict(seed=seed,arm=arm,parent=parent,reference=reference_sha,steps=STEPS,unroll=LEADS,
                  schedule=signature(plan),exposures=hashlib.sha256(json.dumps(pulses).encode()).hexdigest(),
                  backbone=sha(CHECKPOINT),code=sha(Path(__file__)),weight=weight,calibration=anchor,
                  parameters=sum(p.numel() for p in net.parameters()))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00003)
    best,last,curve_path = paths(seed,arm)
    offset,calls,reference_calls,seconds,curve=0,0,0,0.,[]
    if last.exists():
        state=torch.load(last,map_location="cpu")
        assert state["config"]==config
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset,calls,reference_calls,seconds,curve = [state[k] for k in
            ("step","calls","reference_calls","seconds","curve")]
    cases=dev.cases(200,"dev")

    def select(step,stats):
        net.eval()
        metrics=validation(net,native,dev,cases)
        net.train()
        if not curve or metrics["primary"]<min(c["primary"] for c in curve):
            atomic_save(dict(config=config,step=step,model=net.state_dict(),metric=metrics),best)
        curve.append(dict(step=step,calls=calls,reference_calls=reference_calls,seconds=seconds,**metrics,**stats))
        print(seed,arm,step,metrics,flush=True)

    net.train()
    if offset==0:
        select(0,{})
    start=perf_counter()
    stats=[]
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        seq=source.load(rows,20*(burn+LEADS))
        initial=seq[:,:,:20].contiguous()
        ctx=net.prepare(initial)
        paired_ctx=net.prepare(initial.repeat(2,1,1,1,1))
        ref_ctx=reference.prepare(initial)
        h=initial
        event,sign=pulses[step-1]
        with torch.no_grad():
            for k in range(burn):
                h,_=release(net,native,ctx,h,k*20)

        optimizer.zero_grad(set_to_none=True)
        objective=h.new_zeros(())
        for i in range(LEADS):
            j=burn+i
            truth=seq[:,:,20*(j+1):20*(j+2)]
            if i==event:
                published,a,b=matched_release(net,native,ctx,h,j*20,reference,ref_ctx)
                delta=wave(published,a,b,arm,sign)
                h=torch.cat((published+delta,published-delta)).contiguous()
                pulse_energy=delta.square().mean()
                reference_calls+=len(rows)
            elif i==event+1:
                pair,_=release(net,native,paired_ctx,h,j*20)
                center,resp=terms(pair,truth,ctx[1])
                objective=objective+center+weight*resp
                h=pair[:len(rows)].contiguous()
                continue
            else:
                published,_=release(net,native,ctx,h,j*20)
                h=published
            objective=objective+((published-truth)/ctx[1]).square().mean()
        loss=objective/LEADS
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls+=4*len(rows)*(burn+LEADS+1)
        stats.append((loss.item(),g.item(),pulse_energy.item(),center.item(),resp.item()))
        if step%80==0:
            seconds+=perf_counter()-start
            a,b,c,d,e=np.mean(stats,axis=0)
            select(step,dict(train_field=a,grad=b,pulse_energy=c,paired_mean_loss=d,paired_response_loss=e))
            atomic_save(dict(config=config,step=step,calls=calls,reference_calls=reference_calls,seconds=seconds,
                             curve=curve,model=net.state_dict(),optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            stats.clear()
            start=perf_counter()
    assert reference_calls==sum(len(d) for d,_ in plan)
    assert calls==sum(4*len(d)*(k+LEADS+1) for d,k in plan)


def trained(native,seed,arm,last=False):
    chosen,resume,_=paths(seed,arm)
    ck,state=[torch.load(p,map_location="cpu") for p in (chosen,resume)]
    kind="matched_simple" if arm=="simple" else "independent"
    net,parent,_=load(native,kind,seed)
    assert ck["config"]==state["config"] and state["step"]==STEPS
    assert ck["config"]["parent"]==parent and ck["config"]["backbone"]==sha(CHECKPOINT)
    assert ck["step"]==min(state["curve"],key=lambda c:c["primary"])["step"]
    net.load_state_dict(state["model"] if last else ck["model"])
    p=resume if last else chosen
    return net.eval(),dict(seed=seed,arm=arm,steps=state["step"],selected=ck["step"],sha256=sha(p),
                          size=p.stat().st_size,calls=state["calls"],reference_calls=state["reference_calls"],
                          parameters=state["config"]["parameters"],seconds=state["seconds"],
                          schedule=state["config"]["schedule"],exposures=state["config"]["exposures"],
                          pair_weight=state["config"]["weight"])


def audit(native,source,seed,reference):
    case=source.cases(40,"fit",seed)[0]
    seq=source.load([case],40)
    x=seq[:,:,:20].contiguous()
    net,_,_=load(native,"independent",seed)
    ctx=net.prepare(x)
    paired_ctx=net.prepare(x.repeat(2,1,1,1,1))
    measurements=[]
    labels=[]
    sizes=[]
    def observe(_,args):
        if len(labels)%4==0:
            assert args[0].count_nonzero()==0
        labels.append(int(args[1][0]))
        sizes.append(len(args[0]))
    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        first,a,b=matched_release(net,native,ctx,x,0,reference,reference.prepare(x))
        for arm in ("contrast","reversed","field"):
            perturb=wave(first,a,b,arm,1.)
            pair,_=release(net,native,paired_ctx,torch.cat((first+perturb,first-perturb)).contiguous(),20)
            y=seq[:,:,40:60]
            center,response=terms(pair,y,ctx[1])
            direct=((pair-y.repeat(2,1,1,1,1))/ctx[1]).square().mean()
            torch.testing.assert_close(center+response,direct,rtol=2.e-6,atol=1.e-8)
            gradient,=torch.autograd.grad(center+response,first)
            assert gradient.norm()>0 and gradient.isfinite().all()
            measurements.append(dict(arm=arm,energy=float(perturb.square().mean()),
                                     parent_gradient=float(gradient.norm()),paired_response=float(response.detach())))
    finally:
        hook.remove()
    assert labels==[99,66,33,0]*4 and sizes==[1]*4+[2]*12
    np.testing.assert_allclose(measurements[0]["energy"],measurements[1]["energy"],rtol=2.e-6)
    assert all(not p.requires_grad for p in native.net.parameters())
    info=dict(seed=seed,file=case["file"],labels=labels,batch_sizes=sizes,measurements=measurements)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("audit","train"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    n=Native()
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev") if a.task=="train" else None
    anchor=calibration()
    (R/f"{TAG}_source_weight.json").write_text(json.dumps(anchor,indent=2)+"\n")
    for seed in a.seeds:
        simple,sha_ref,_=load(n,"matched_simple",seed)
        simple.requires_grad_(False)
        if a.task=="audit":
            audit(n,source,seed,simple)
        else:
            for arm in a.arms:
                fit(n,source,dev,seed,arm,simple,sha_ref,anchor)
