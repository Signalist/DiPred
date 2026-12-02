"""Isolate ongoing updates to the signed contrast of the two physical-time pools."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT, groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import BATCH, SCALE, STEPS, batch_plan
from .simple_res_pool_long import extension_plan, paths as long_paths

TAG="contrast_evolution"
TRAIN_ARMS=("initial_sign","initial_value")
ACTIONS=("dynamic",*TRAIN_ARMS,"previous_sign","initial_size","shared_after_first")


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def use_contrast(current,state,mode):
    if state is None or mode=="dynamic":
        return current
    initial,previous=state
    if mode=="initial_value":
        return initial
    if mode=="initial_size":
        return torch.where(current>=0,initial.abs(),-initial.abs())
    if mode=="shared_after_first":
        return torch.zeros_like(current)
    source={"initial_sign":initial,"previous_sign":previous}[mode]
    return torch.where(source>=0,current.abs(),-current.abs())


def release(net,native,h,state,mode,diagnostics=False):
    p=draw(native,h)
    gates=[]
    net.observe=lambda k,d,g,m:gates.append(g)
    try:
        q=p+SCALE*net((h-native.mean)/native.std,(p-native.mean)/native.std)
    finally:
        net.observe=None
    # Half the difference between the mean of history[-4:]+point[:16]
    # and the whole history. All terms use the current trajectory's physical units.
    current=(p[:,:,:16]-h[:,:,:16]).mean(2,keepdim=True)*.4
    chosen=use_contrast(current,state,mode)
    g=gates[0]-gates[1]
    v=q if chosen is current else q+g*(chosen-current)
    context=(current if state is None else state[0],current)
    details=(q,g,current) if diagnostics else None
    return v.contiguous(),context,details


@torch.inference_mode()
def validate(net,native,dev,arm):
    entries=[]
    for batch in groups(dev.cases(200,"dev"),4):
        seq=dev.load(batch,200);h=seq[:,:,:20].contiguous();state=None
        for t in range(0,200,20):
            h,state,_=release(net,native,h,state,arm)
            values=(h-seq[:,:,20+t:40+t]).square().mean((1,2,3,4)).cpu().tolist()
            entries.extend((r["re"],r["file"],t,value) for r,value in zip(batch,values))
    d=pd.DataFrame(entries,columns=["condition","file","t","mse"])
    return d.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()


def schedule_digest(plan):
    return hashlib.sha256(json.dumps([([(r["file"],r["start"]) for r in b],s,n) for b,s,n in plan]).encode()).hexdigest()


def fit(native,train,dev,plans,arm,seed):
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    assert sum(p.numel() for p in net.parameters())==3042
    reference=torch.load(long_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    keys=[schedule_digest(plan) for plan in plans]
    assert keys==[reference["first_schedule"],reference["extra_schedule"]]
    cfg=dict(model=arm,seed=seed,batch=BATCH,steps=2*STEPS,schedules=keys,code=sha(Path(__file__)),
             operator=sha(ROOT/"simple_res_velocity.py"),backbone=sha(CHECKPOINT),params=3042)
    selected,resume,curve_path=paths(arm,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,calls,seconds,best=0,0,0.,float("inf")
    curve=[]
    if resume.exists():
        c=torch.load(resume,map_location="cpu")
        assert c["config"]==cfg
        first,calls,seconds,best,curve=(c[k] for k in ("step","calls","seconds","best","curve"))
        net.load_state_dict(c["model"]);opt.load_state_dict(c["optimizer"]);sched.load_state_dict(c["scheduler"])
        torch.set_rng_state(c["rng"]);torch.cuda.set_rng_state_all(c["cuda_rng"])
    clock=perf_counter();terms=[]
    for step in range(first+1,2*STEPS+1):
        if step==STEPS+1:
            for group in opt.param_groups:
                group["lr"]=group["initial_lr"]=.0005
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,n=plans[(step-1)//STEPS][(step-1)%STEPS]
        seq=train.load(batch,(burn+n)*20);h=seq[:,:,:20].contiguous();state=None
        with torch.no_grad():
            for _ in range(burn):
                h,state,_=release(net,native,h,state,arm)
        loss=0.;opt.zero_grad(set_to_none=True)
        for j in range(burn,burn+n):
            h,state,_=release(net,native,h,state,arm)
            loss=loss+((h-seq[:,:,20+20*j:40+20*j])/SCALE).square().mean()/n
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step();calls+=4*len(batch)*(burn+n)
        terms.append((float(loss.detach()),float(grad)))
        if step%160==0:
            seconds+=perf_counter()-clock
            score=validate(net,native,dev,arm)
            l,g=np.mean(terms,axis=0);terms.clear()
            curve.append(dict(step=step,calls=calls,train_seconds=seconds,train_loss=l,grad=g,mse=score))
            if score<best:
                best=score
                atomic_save(dict(config=cfg,step=step,best=best,model=net.state_dict()),selected)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            atomic_save(dict(config=cfg,step=step,seconds=seconds,calls=calls,best=best,model=net.state_dict(),
                             curve=curve,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            print(arm,seed,step,score,best,flush=True)
            clock=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arms",nargs="+",choices=TRAIN_ARMS,default=TRAIN_ARMS)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    a=p.parse_args()
    native=Native()
    train,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in a.seeds:
        plans=[batch_plan(train,seed),extension_plan(train,seed)]
        for arm in a.arms:fit(native,train,dev,plans,arm,seed)
