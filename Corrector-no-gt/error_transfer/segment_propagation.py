"""Propagate a velocity residual between consecutive five-frame segments with a learned native-reference adjustment."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .contrast_evolution import schedule_digest
from .data import ROOT,Episodes,groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import BATCH,STEPS,SCALE,batch_plan
from .simple_res_pool_long import extension_plan,paths as pool_paths

TAG="segment_propagation"
ARMS=("ordered","mean","clear")


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def release(net,native,h,state,arm,intervention=None):
    p=draw(native,h)
    captured=[]
    net.observe=lambda k,disp,g,m:captured.append((disp,g))
    try:
        direct=SCALE*net((h-native.mean)/native.std,(p-native.mean)/native.std)
    finally:net.observe=None
    gate=captured[0][0]/4.
    native_weight=(1.+captured[0][1])*.5
    previous_point,previous_error=(h[:,:,-5:],torch.zeros_like(h[:,:,-5:])) if state is None else state
    values=[];corrections=[]
    for j in range(0,20,5):
        sl=slice(j,j+5)
        past=previous_error
        if arm=="clear" or (intervention=="reset_window" and j==0):
            past=torch.zeros_like(past)
        elif arm=="mean" or intervention=="mean":
            past=past.mean(2,keepdim=True)
        elif intervention=="reverse":
            past=past.flip((2,))
        point=p[:,:,sl]
        # R(t)=R(t-5)+[Y(t)-Y(t-5)]-[P(t)-P(t-5)]. The coefficient
        # learns how much of the native-reference change to retain.
        proposal=past+native_weight[:,:,sl]*(previous_point-point)
        correction=direct[:,:,sl]+gate[:,:,sl]*(proposal-direct[:,:,sl])
        values.append(point+correction);corrections.append(correction)
        previous_point,previous_error=point,correction
    return torch.cat(values,2).contiguous(),(previous_point,previous_error),(p,direct,gate,torch.cat(corrections,2))


@torch.inference_mode()
def validation(net,native,dev,arm):
    records=[]
    for batch in groups(dev.cases(200,"dev"),4):
        seq=dev.load(batch,200);h=seq[:,:,:20].contiguous();state=None
        for t in range(0,200,20):
            h,state,_=release(net,native,h,state,arm)
            err=(h-seq[:,:,20+t:40+t]).square().mean((1,2,3,4)).cpu().tolist()
            records.extend((r["re"],r["file"],t,e) for r,e in zip(batch,err))
    f=pd.DataFrame(records,columns=["condition","file","t","mse"])
    return f.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()


def train(native,ds,dev,seed,arm,plans):
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    selected,end,curvefile=paths(arm,seed)
    ref=torch.load(pool_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    schedules=[schedule_digest(p) for p in plans]
    assert schedules==[ref["first_schedule"],ref["extra_schedule"]]
    cfg=dict(seed=seed,arm=arm,schedules=schedules,params=sum(p.numel() for p in net.parameters()),steps=960,
             source=sha(Path(__file__)),operator=sha(ROOT/"simple_res_velocity.py"),backbone=sha(CHECKPOINT))
    assert cfg["params"]==3042
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,elapsed,calls=0,float("inf"),0.,0;curve=[]
    if end.exists():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,elapsed,calls,curve=(ck[k] for k in ("step","best","elapsed","calls","curve"))
    clock=perf_counter();losses=[]
    for step in range(first+1,2*STEPS+1):
        if step==STEPS+1:
            for group in opt.param_groups:group["lr"]=group["initial_lr"]=.0005
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,n=plans[(step-1)//STEPS][(step-1)%STEPS]
        seq=ds.load(batch,(burn+n)*20);h=seq[:,:,:20].contiguous();state=None
        with torch.no_grad():
            for _ in range(burn):h,state,_=release(net,native,h,state,arm)
        loss=0.;opt.zero_grad(set_to_none=True)
        for j in range(burn,burn+n):
            h,state,_=release(net,native,h,state,arm)
            loss=loss+((h-seq[:,:,20+20*j:40+20*j])/SCALE).square().mean()/n
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step();calls+=4*len(batch)*(burn+n)
        losses.append((float(loss.detach()),float(grad)))
        if step%160==0:
            elapsed+=perf_counter()-clock
            mse=validation(net,native,dev,arm)
            l,g=np.mean(losses,axis=0);losses.clear()
            curve.append(dict(step=step,mse=mse,train_loss=l,grad=g,calls=calls,seconds=elapsed))
            if mse<best:
                best=mse;atomic_save(dict(config=cfg,model=net.state_dict(),step=step,best=best),selected)
            atomic_save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),step=step,best=best,
                             elapsed=elapsed,calls=calls,curve=curve),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("segment",seed,arm,step,mse,best,flush=True);clock=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS);a=p.parse_args()
    native=Native();train_data,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in a.seeds:
        plans=[batch_plan(train_data,seed),extension_plan(train_data,seed)]
        for arm in a.arms:train(native,train_data,dev,seed,arm,plans)
