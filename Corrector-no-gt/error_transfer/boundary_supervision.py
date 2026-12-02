"""Supervise signed five-frame residual changes across actual autonomous window boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .contrast_evolution_score import components
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .matched_full_score import PERIODS, load
from .six_window_feedback import LEADS, STEPS, training_plan

TAG="boundary_supervision"
ARMS=("signed","endpoint","field","simple")
R=ROOT/"results"
SUPERVISION=.25
STRIDE=5


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def boundary_loss(before,after,arm):
    a,b=before[:,:,-STRIDE:],after[:,:,:STRIDE]
    if arm=="signed":
        return .5*(b-a).square().mean()
    if arm=="endpoint":
        return .5*(a.square().mean()+b.square().mean())
    return a.new_zeros(())


def init(native,arm,seed):
    return load(native,"matched_simple" if arm=="simple" else "independent",seed)


def release(net,native,ctx,h,t):
    point,a,b=net.issue(native,ctx,h,t)
    return (point+a+b).contiguous(),point


def fit(native,source,dev,arm,seed):
    model,parent,_=init(native,arm,seed)
    model.train()
    plan=training_plan(source,seed)
    identities=[([(r["file"],r["start"]) for r in rows],burn) for rows,burn in plan]
    cfg=dict(arm=arm,seed=seed,parent=parent,parameters=sum(x.numel() for x in model.parameters()),
             schedule=hashlib.sha256(json.dumps(identities).encode()).hexdigest(),steps=STEPS,
             unroll=LEADS,weight=SUPERVISION,span=STRIDE,backbone=sha(CHECKPOINT),code=sha(Path(__file__)))
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1.e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    bestfile,resume,curvefile=paths(arm,seed)
    offset,best,calls,seconds,curve=0,float("inf"),0,0.,[]
    if resume.exists():
        saved=torch.load(resume,map_location="cpu")
        assert saved["config"]==cfg
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset,best,calls,seconds,curve=[saved[k] for k in ("step","best","calls","seconds","curve")]

    devcases=dev.cases(200,"dev")

    def select(step,stats):
        nonlocal best
        model.eval()
        data=validation(model,native,dev,devcases)
        model.train()
        curve.append(dict(step=step,calls=calls,seconds=seconds,**data,**stats))
        if data["primary"]<best:
            best=data["primary"]
            atomic_save(dict(config=cfg,model=model.state_dict(),step=step,metric=data),bestfile)
        print(seed,arm,step,data,flush=True)

    if offset==0:
        select(0,{})
    start=perf_counter()
    trace=[]
    for step,(rows,burn) in enumerate(plan[offset:],offset+1):
        series=source.load(rows,20*(burn+LEADS))
        h=series[:,:,:20].contiguous()
        ctx=model.prepare(h)
        scale=ctx[1]
        previous=None
        with torch.no_grad():
            for j in range(burn):
                h,_=release(model,native,ctx,h,j*20)
                previous=(h-series[:,:,20*(j+1):20*(j+2)])/scale

        opt.zero_grad(set_to_none=True)
        frame=scale.new_zeros(())
        edge=scale.new_zeros(())
        pairs=0
        for j in range(burn,burn+LEADS):
            h,_=release(model,native,ctx,h,j*20)
            current=(h-series[:,:,20*(j+1):20*(j+2)])/scale
            frame=frame+current.square().mean()
            if previous is not None:
                edge=edge+boundary_loss(previous,current,arm)
                pairs+=1
            previous=current
        assert pairs==(LEADS if burn else LEADS-1)
        field_loss=frame/LEADS
        edge_loss=edge/pairs
        (field_loss+SUPERVISION*edge_loss).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls+=4*len(rows)*(burn+LEADS)
        trace.append((float(field_loss.detach()),float(edge_loss.detach()),float(grad)))
        if step%80==0:
            seconds+=perf_counter()-start
            m,d,g=np.mean(trace,axis=0)
            select(step,dict(train_field=m,train_aux=d,grad=g))
            atomic_save(dict(config=cfg,model=model.state_dict(),step=step,best=best,calls=calls,seconds=seconds,
                             curve=curve,optimizer=opt.state_dict(),scheduler=lr.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            trace.clear()
            start=perf_counter()


@torch.inference_mode()
def score(native,dev,arm,seed):
    model,parent,_=init(native,arm,seed)
    best,resume,_=paths(arm,seed)
    selected=torch.load(best,map_location="cpu")
    state=torch.load(resume,map_location="cpu")
    assert selected["config"]==state["config"] and state["step"]==STEPS
    assert selected["config"]["parent"]==parent
    model.load_state_dict(selected["model"])
    model.eval()
    data=[]
    change=[]
    labels=[]

    def observe(_,args):
        if not labels:
            assert args[0].count_nonzero()==0
        labels.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(observe)
    try:
        for case in dev.cases(400,"dev"):
            seq=dev.load([case],400)
            h=seq[:,:,:20].contiguous()
            ctx=model.prepare(h)
            obs=dict(file=case["file"],condition=case["re"],origin=case["start"])
            history=[]
            old=None
            for t in range(0,400,20):
                labels.clear()
                h,raw=release(model,native,ctx,h,t)
                assert labels==[99,66,33,0]
                actual=seq[:,:,20+t:40+t]
                emitted=h-raw
                target=actual-raw
                if old is not None:
                    predicted=emitted[:,:,:STRIDE]-old[0][:,:,-STRIDE:]
                    expected=target[:,:,:STRIDE]-old[1][:,:,-STRIDE:]
                    change.append(dict(**obs,t=t,mse=float((predicted-expected).square().mean()),
                                       energy=float(expected.square().mean())))
                old=emitted,target
                history.append(h-actual)
            for lo,hi in PERIODS:
                vals=components(history[(lo-1)//20:hi//20])
                data.append(dict(**obs,lo=lo,hi=hi,**vals))
    finally:
        hook.remove()
    digest=sha(best)
    for key,rows in (("parts",data),("change",change)):
        pd.DataFrame(rows).assign(weight_sha256=digest).to_csv(R/f"{TAG}_{arm}_{seed}_{key}.csv.gz",index=False)
    print(arm,seed,len(data),len(change),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    native=Native()
    dev=Episodes("dipred","dev")
    source=Episodes("dipred","fit") if a.task=="train" else None
    for seed in a.seeds:
        for arm in a.arms:
            if a.task=="train":
                fit(native,source,dev,arm,seed)
            else:
                score(native,dev,arm,seed)
