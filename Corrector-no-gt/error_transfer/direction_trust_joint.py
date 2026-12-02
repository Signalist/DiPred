"""Jointly train the original 3042 parameters to accept, attenuate or reverse a temporal contrast."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .contrast_evolution import schedule_digest
from .data import ROOT,Episodes,groups
from .direction_trust import ARMS
from .full_residual import draw
from .full_residual_train import atomic_save
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import BATCH, SCALE, STEPS, batch_plan
from .simple_res_pool_long import extension_plan,paths as pool_paths

TAG="direction_trust_joint"


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def release(net,native,h,previous,arm,mode="trained"):
    point=draw(native,h);captured=[]
    net.observe=lambda k,disp,g,m:captured.append((disp,g))
    try:
        q=point+SCALE*net((h-native.mean)/native.std,(point-native.mean)/native.std)
    finally:
        net.observe=None
    d=.4*(point[:,:,:16]-h[:,:,:16]).mean(2,keepdim=True)
    shift=captured[0][0]/4.
    s=(.5+shift)/(1.+.5*shift)
    if arm=="amplitude" or mode=="positive":
        s=s.abs()
    if mode=="current":s=torch.ones_like(s)
    conflict=torch.zeros_like(d,dtype=torch.bool) if previous is None else (d>=0)!=(previous>=0)
    message=(captured[0][1]-captured[1][1])*d*conflict
    v=q+(s-1.)*message
    return v.contiguous(),d,(q,s,message)


@torch.inference_mode()
def validation(head,native,dev,arm):
    entries=[]
    for batch in groups(dev.cases(200,"dev"),4):
        seq=dev.load(batch,200);h=seq[:,:,:20].contiguous();prev=None
        for t in range(0,200,20):
            h,prev,_=release(head,native,h,prev,arm)
            err=(h-seq[:,:,20+t:40+t]).square().mean((1,2,3,4)).cpu().tolist()
            entries.extend((r["file"],r["re"],t,e) for r,e in zip(batch,err))
    df=pd.DataFrame(entries,columns=["file","re","t","mse"])
    return df.query("t>=20").groupby(["re","file"]).mse.mean().groupby(level=0).mean().mean()


def fit(native,train,dev,arm,seed,plans):
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    selected,end,curvefile=paths(arm,seed)
    parent=torch.load(pool_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    schedules=[schedule_digest(x) for x in plans]
    assert schedules==[parent["first_schedule"],parent["extra_schedule"]]
    cfg=dict(arm=arm,seed=seed,schedules=schedules,steps=960,params=sum(p.numel() for p in net.parameters()),
             source=sha(Path(__file__)),operator=sha(ROOT/"simple_res_velocity.py"),backbone=sha(CHECKPOINT))
    assert cfg["params"]==3042
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,elapsed,calls=0,float("inf"),0.,0;curve=[]
    if end.exists():
        ck=torch.load(end,map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,elapsed,calls,curve=(ck[k] for k in ("step","best","elapsed","calls","curve"))
    losses=[];clock=perf_counter()
    for step in range(first+1,2*STEPS+1):
        if step==STEPS+1:
            for group in opt.param_groups:
                group["lr"]=group["initial_lr"]=.0005
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,n=plans[(step-1)//STEPS][(step-1)%STEPS]
        seq=train.load(batch,20*(burn+n));h=seq[:,:,:20].contiguous();prev=None
        with torch.no_grad():
            for _ in range(burn):h,prev,_=release(net,native,h,prev,arm)
        loss=0.;opt.zero_grad(set_to_none=True)
        for j in range(burn,burn+n):
            h,prev,_=release(net,native,h,prev,arm)
            loss=loss+((h-seq[:,:,20+20*j:40+20*j])/SCALE).square().mean()/n
        loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step();calls+=4*len(batch)*(burn+n)
        losses.append((float(loss.detach()),float(g)))
        if step%160==0:
            elapsed+=perf_counter()-clock
            main=validation(net,native,dev,arm);l,grad=np.mean(losses,axis=0);losses.clear()
            curve.append(dict(step=step,mse=main,calls=calls,seconds=elapsed,train_loss=l,grad=grad))
            if main<best:
                best=main;atomic_save(dict(config=cfg,step=step,model=net.state_dict(),best=best),selected)
            atomic_save(dict(config=cfg,step=step,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,elapsed=elapsed,
                             calls=calls,curve=curve),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,step,best,flush=True)
            clock=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);a=p.parse_args()
    native=Native();train,dev=(Episodes("dipred",r) for r in ("fit","dev"))
    for seed in a.seeds:
        plans=[batch_plan(train,seed),extension_plan(train,seed)]
        for arm in ARMS:fit(native,train,dev,arm,seed,plans)
