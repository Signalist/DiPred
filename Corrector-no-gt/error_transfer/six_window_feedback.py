"""Isolate the effect of retaining gradients across six windows of the exact native rollout."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .contrast_evolution_score import components
from .data import ROOT,Episodes,groups
from .full_residual_train import atomic_save, random_batch
from .metrics import record
from .simple_res_correspondence_score import load as original
from .simple_res_dynamics import SCALE,issue
from .simple_res_dynamics_score import PERIODS

TAG="six_window_feedback"
R=ROOT/"results"
ARMS=("full","cut3","simple_full")
STEPS=160
LEADS=6


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def training_plan(ds,seed):
    rng=np.random.default_rng(19211+seed)
    return [(random_batch(ds,rng,4),int(rng.integers(0,5))) for _ in range(STEPS)]


def unroll(net,n,initial,start,arm):
    h=initial
    for offset in range(LEADS):
        if arm=="cut3" and offset==3:h=h.detach()
        h,_=issue(net,n,h,"simple")
        yield h,start+offset


@torch.inference_mode()
def assess(n,net,dev,arm,seed,H=200,extra=False,full=False):
    cases=[dict(r,start=s) for r in dev.rows for s in (100,300,500)] if extra else dev.cases(H,"dev")
    calls=[];windows=[];parts=[]
    def hook(_,args):
        if not calls:assert args[0].count_nonzero()==0
        calls.append(int(args[1][0]))
    hm=n.net.net.register_forward_pre_hook(hook)
    try:
        for batch in groups(cases,1 if full else 4):
            seq=dev.load(batch,H);h=seq[:,:,:20].contiguous();errors=[]
            for t in range(0,H,20):
                calls.clear();h,_=issue(net,n,h,"simple")
                assert calls==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if full:
                    record(windows,"dipred",seed,"dev",arm,batch,t,h,y);errors.append(h-y)
                else:
                    windows.extend(dict(file=r["file"],condition=r["re"],t=t,mse=e)
                         for r,e in zip(batch,(h-y).square().mean((1,2,3,4)).tolist()))
            if full:
                r=batch[0]
                for lo,hi in PERIODS:
                    if hi<=H:
                        parts.append(dict(file=r["file"],condition=r["re"],origin=r["start"],lo=lo,hi=hi,
                                          **components(errors[(lo-1)//20:hi//20])))
    finally:hm.remove()
    return pd.DataFrame(windows),pd.DataFrame(parts)


def initial(n,arm,seed):
    return original("long_simple" if arm=="simple_full" else "long_pool_fixed",seed,n)


def train(n,ds,dev,arm,seed,plan):
    net,parent=initial(n,arm,seed);net.train()
    bestfile,end,curvefile=paths(arm,seed)
    cfg=dict(arm=arm,seed=seed,parent=parent,source=sha(Path(__file__)),steps=STEPS,unroll=LEADS,
             backbone=sha(CHECKPOINT),params=sum(p.numel() for p in net.parameters()),
             schedule=hashlib.sha256(json.dumps([([(r["file"],r["start"]) for r in b],burn) for b,burn in plan]).encode()).hexdigest())
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    first,best,elapsed,calls,curve=0,np.inf,0.,0,[]
    if end.exists():
        c=torch.load(end,map_location="cpu");assert c["config"]==cfg
        net.load_state_dict(c["model"]);opt.load_state_dict(c["optimizer"]);sched.load_state_dict(c["scheduler"])
        torch.set_rng_state(c["rng"]);torch.cuda.set_rng_state_all(c["cuda_rng"])
        first,best,elapsed,calls,curve=(c[k] for k in ("step","best","seconds","calls","curve"))
    def select(step):
        nonlocal best
        d,_=assess(n,net,dev,arm,seed)
        mse=d.query('t>=20').groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        if mse<best:
            best=mse;atomic_save(dict(config=cfg,mse=mse,step=step,model=net.state_dict()),bestfile)
        return mse
    if first==0:curve.append(dict(step=0,mse=select(0),calls=0,seconds=0.))
    clock=perf_counter();log=[]
    for i in range(first+1,STEPS+1):
        batch,burn=plan[i-1]
        seq=ds.load(batch,20*(burn+LEADS));h=seq[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):h,_=issue(net,n,h,"simple")
        opt.zero_grad(set_to_none=True)
        loss=0.
        for p,j in unroll(net,n,h,burn,arm):
            loss=loss+((p-seq[:,:,20+20*j:40+20*j])/SCALE).square().mean()/LEADS
        loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        calls+=4*len(batch)*(burn+LEADS);log.append((float(loss.detach()),float(g)))
        if i%80==0:
            elapsed+=perf_counter()-clock
            mse=select(i);l,g=np.mean(log,axis=0)
            curve.append(dict(step=i,mse=mse,calls=calls,seconds=elapsed,loss=l,grad=g))
            atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best,curve=curve,calls=calls,seconds=elapsed,
                optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,i,mse,flush=True);log.clear();clock=perf_counter()


def load(n,arm,seed):
    best,end,_=paths(arm,seed);assert torch.load(end,map_location="cpu")["step"]==STEPS
    model,parent=initial(n,arm,seed)
    ck=torch.load(best,map_location="cpu")
    assert ck["config"]["parent"]==parent
    model.load_state_dict(ck["model"])
    return model.eval(),sha(best)


def stem(arm,seed,extra):
    return f"{TAG}_{arm}_{seed}_{'extra' if extra else 'dev'}"


def score(n,dev,arm,seed,extra):
    net,checksum=load(n,arm,seed)
    out=assess(n,net,dev,arm,seed,200 if extra else 400,extra,True)
    for d,label in zip(out,("windows","parts")):
        d.assign(weight_sha256=checksum).to_csv(R/f"{stem(arm,seed,extra)}_{label}.csv.gz",index=False)
    print(stem(arm,seed,extra),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    n=Native();dev=Episodes("dipred","dev")
    if a.task=="train":ds=Episodes("dipred","fit")
    for s in a.seeds:
        if a.task=="train":plan=training_plan(ds,s)
        for arm in a.arms:
            if a.task=="train":train(n,ds,dev,arm,s,plan)
            else:score(n,dev,arm,s,a.extra)
