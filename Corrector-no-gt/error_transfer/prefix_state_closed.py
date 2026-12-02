"""Optimize and compare the measured-prefix readouts on their own autonomous velocity histories."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .contrast_evolution_score import components
from .data import ROOT, Episodes, groups
from .full_residual_train import atomic_save, random_batch
from .metrics import record
from .prefix_state import ARMS, TAG, build, files
from .residual_change_data import expand, observe
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS

STEPS=320
RESULTS=ROOT/"results"


def paths(arm,seed,width):
    stem=f"{TAG}_closed_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),RESULTS/(stem+"_curve.csv")


def trained(arm,seed,width,stage):
    f,last,_=(files if stage=="common" else paths)(arm,seed,width)
    assert torch.load(last,map_location="cpu")["step"]==(640 if stage=="common" else STEPS)
    ck=torch.load(f,map_location="cpu")
    head=build(arm,seed,width);head.load_state_dict(ck["model"])
    return head.eval(), sha(f)


def release(pool,native,head,state,h,j,mode="normal"):
    q,x=observe(pool,native,h)
    win=torch.full((len(h),),j,device=h.device,dtype=torch.long)
    value=head(state,x,win)
    if mode=="mean_release":
        value=value.mean(2,keepdim=True).expand_as(value)
    return (q+SCALE*expand(value)).contiguous()


def scored_name(stage,arm,width,seed,action,extra):
    return f"{TAG}_{stage}_{arm}_w{width}_{seed}_{action}_{'extra' if extra else 'dev'}"


@torch.inference_mode()
def assess(native,pool,head,ds,horizon,seed,action="normal",extra=False,full=True,batch_size=1):
    cases=([dict(r,start=o) for r in ds.rows for o in (100,300,500)] if extra else ds.cases(horizon,"dev"))
    rows=[];part=[];trace=[]
    def called(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        for batch in groups(cases,batch_size):
            seq=ds.load(batch,horizon)
            h=seq[:,:,:20].contiguous()
            state=head.encode(h,"reverse" if action=="reverse" else None)
            error=[]
            for t in range(0,horizon,20):
                trace.clear()
                h=release(pool,native,head,state,h,t//20,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if full:
                    assert len(batch)==1
                    record(rows,"dipred",seed,"dev",head.arm,batch,t,h,y)
                    error.append(h-y)
                else:
                    for c,m in zip(batch,(h-y).square().mean((1,2,3,4)).tolist()):
                        rows.append(dict(condition=c["re"],file=c["file"],t=t,mse=m))
            if full:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=horizon:
                        part.append(dict(condition=c["re"],file=c["file"],origin=c["start"],lo=lo,hi=hi,
                                         **components(error[(lo-1)//20:hi//20])))
    finally:hook.remove()
    return pd.DataFrame(rows),pd.DataFrame(part)


def paired_plan(ds,seed):
    rng=np.random.default_rng(seed+11773)
    result=[]
    for _ in range(STEPS):
        batch=[]
        for c in random_batch(ds,rng,2):
            other=4*int(rng.integers((c["frames"]-220)//4+1))
            if other==c["start"]:
                other=(other+4)%(4*((c["frames"]-220)//4+1))
            batch.extend((c,dict(c,start=other)))
        result.append((batch,int(rng.integers(0,8))))
    return result


def train(pool,native,tr,dev,arm,seed,width,plan,poolsha):
    head,initial=trained(arm,seed,width,"common")
    bestfile,last,curvefile=paths(arm,seed,width)
    cfg=dict(arm=arm,seed=seed,width=width,source=sha(Path(__file__)),head=initial,pool=poolsha,
             steps=STEPS,schedule=hashlib.sha256(json.dumps([([(r["file"],r["start"]) for r in b],n)
                                                             for b,n in plan]).encode()).hexdigest())
    opt=torch.optim.AdamW(head.parameters(),lr=.0004,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    step0,best,seconds,calls,curve=0,np.inf,0.,0,[]
    if last.exists():
        ck=torch.load(last,map_location="cpu");assert ck["config"]==cfg
        head.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        step0,best,seconds,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    def select(step):
        nonlocal best
        rows,_=assess(native,pool,head,dev,200,seed,full=False,batch_size=4)
        m=rows.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        if m<best:
            best=m;atomic_save(dict(config=cfg,model=head.state_dict(),step=step,mse=m),bestfile)
        return m
    if step0==0:
        curve.append(dict(step=0,mse=select(0),seconds=0.,calls=0))
    clock=perf_counter();losses=[]
    for step in range(step0+1,STEPS+1):
        batch,burn=plan[step-1]
        seq=tr.load(batch,20*(burn+3))
        h=seq[:,:,:20].contiguous()
        state=head.encode(h)
        with torch.no_grad():
            for j in range(burn):h=release(pool,native,head,state,h,j)
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+3):
            h=release(pool,native,head,state,h,j)
            err=(h-seq[:,:,20+20*j:40+20*j])/SCALE
            level=err.square().mean()
            seg=err.unflatten(2,(4,5)).mean(3)
            objective=(.5*level+.25*(seg[::2]-seg[1::2]).square().mean()+
                       .25*seg.diff(dim=2).square().mean())
            loss=loss+(level if arm=="unpaired_loss" else objective)/3
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()));calls+=4*len(batch)*(burn+3)
        if step%160==0:
            seconds+=perf_counter()-clock
            score=select(step)
            curve.append(dict(step=step,mse=score,loss=np.mean(losses),calls=calls,seconds=seconds))
            atomic_save(dict(config=cfg,model=head.state_dict(),step=step,best=best,calls=calls,seconds=seconds,
                             curve=curve,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("closed",seed,arm,width,step,score,flush=True);losses.clear();clock=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["train","score"]);p.add_argument("--stage",choices=["common","closed"],default="closed")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["ordered","unordered","endpoints"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--width",type=int,default=12)
    p.add_argument("--actions",nargs="+",choices=["normal","reverse","mean_release"],default=["normal"])
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    if a.task=="train":tr=Episodes("dipred","fit")
    for seed in a.seeds:
        pool,poolsha=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
        if a.task=="train":plan=paired_plan(tr,seed)
        for arm in a.arms:
            if a.task=="train":
                train(pool,native,tr,dev,arm,seed,a.width,plan,poolsha)
            else:
                model,digest=trained(arm,seed,a.width,a.stage)
                for mode in a.actions:
                    windows,parts=assess(native,pool,model,dev,200 if a.extra else 400,seed,mode,a.extra)
                    stem=scored_name(a.stage,arm,a.width,seed,mode,a.extra)
                    for data,kind in ((windows,"windows"),(parts,"parts")):
                        data.assign(head_sha256=digest,pool_sha256=poolsha).to_csv(RESULTS/(stem+"_"+kind+".csv.gz"),index=False)
                    print(stem,flush=True)
