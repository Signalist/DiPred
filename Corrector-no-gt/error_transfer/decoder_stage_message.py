"""Spend the original Simple parameter budget on a learned message from the last DiPred update."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .contrast_evolution import schedule_digest
from .data import ROOT,Episodes
from .decoder_residual_closed import R
from .full_residual import draw
from .full_residual_train import atomic_save
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import SCALE,STEPS,batch_plan
from .simple_res_pool_long import extension_plan,paths as reference_paths
from .simple_res_dynamics_score import PERIODS
from .contrast_evolution_score import components
from .metrics import record

TAG="decoder_stage_message"
ARMS=("ordered","mean","unsigned")
ACTIONS=("normal","reverse")
BUDGET=960


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def release(native,net,history,arm,action="normal"):
    clean=[]
    def save(_,args,out):
        clean.append(out)
    hook=native.net.net.register_forward_hook(save)
    try:
        point=draw(native,history)
    finally:
        hook.remove()
    assert len(clean)==4
    gates=[]
    def read(index,displacement,gain,message):
        if index==0:gates.append(displacement/4)
    net.observe=read
    try:
        direct=SCALE*net((history-native.mean)/native.std,(point-native.mean)/native.std)
    finally:
        net.observe=None
    stage_update=(clean[-1]-clean[-2])*native.std
    mean=stage_update.mean(2,keepdim=True)
    wave=stage_update-mean
    if arm=="mean":wave=torch.zeros_like(wave)
    elif arm=="unsigned":wave=wave.abs()
    if action=="reverse":wave=wave.flip((2,))
    message=gates[0]*(mean+wave)
    v=(point+direct+message).contiguous()
    return v, (point,direct,message,stage_update)


@torch.inference_mode()
def evaluate(native,net,ds,arm,seed,horizon,action="normal",extra=False,full=False):
    cases=([dict(r,start=o) for r in ds.rows for o in (100,300,500)] if extra else ds.cases(horizon,"dev"))
    rows=[];parts=[];trace=[]
    def call(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    token=native.net.net.register_forward_pre_hook(call)
    try:
        count=1 if full else 4
        for i in range(0,len(cases),count):
            batch=cases[i:i+count]
            seq=ds.load(batch,horizon);h=seq[:,:,:20].contiguous();errors=[]
            for t in range(0,horizon,20):
                trace.clear();h,_=release(native,net,h,arm,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if full:
                    record(rows,"dipred",seed,"dev",arm,batch,t,h,y);errors.append(h-y)
                else:
                    err=(h-y).square().mean((1,2,3,4)).tolist()
                    rows.extend(dict(condition=c["re"],file=c["file"],t=t,mse=e) for c,e in zip(batch,err))
            if full:
                for lo,hi in PERIODS:
                    if hi<=horizon:
                        c=batch[0]
                        parts.append(dict(file=c["file"],origin=c["start"],condition=c["re"],lo=lo,hi=hi,
                                         **components(errors[(lo-1)//20:hi//20])))
    finally:
        token.remove()
    return pd.DataFrame(rows),pd.DataFrame(parts)


def train(native,ds,dev,seed,arm,plans):
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    checkpoint,last,curvefile=paths(arm,seed)
    reference=torch.load(reference_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    schedules=[schedule_digest(p) for p in plans]
    assert schedules==[reference["first_schedule"],reference["extra_schedule"]]
    cfg=dict(seed=seed,arm=arm,steps=BUDGET,schedules=schedules,source=sha(Path(__file__)),backbone=sha(CHECKPOINT),
             params=sum(p.numel() for p in net.parameters()),operator=sha(ROOT/"simple_res_velocity.py"))
    assert cfg["params"]==3042
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,seconds,calls,curve=0,np.inf,0.,0,[]
    if last.exists():
        ck=torch.load(last,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,seconds,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
    started=perf_counter();losses=[]
    for step in range(first+1,BUDGET+1):
        if step==STEPS+1:
            for group in opt.param_groups:group["lr"]=group["initial_lr"]=.0005
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,n=plans[(step-1)//STEPS][(step-1)%STEPS]
        seq=ds.load(batch,20*(burn+n));h=seq[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):h,_=release(native,net,h,arm)
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+n):
            h,_=release(native,net,h,arm)
            loss=loss+((h-seq[:,:,20+20*j:40+20*j])/SCALE).square().mean()/n
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        calls+=4*len(batch)*(burn+n);losses.append((float(loss.detach()),float(grad)))
        if step%160==0:
            seconds+=perf_counter()-started
            df,_=evaluate(native,net,dev,arm,seed,200)
            mse=df.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
            a,b=np.mean(losses,axis=0)
            curve.append(dict(step=step,mse=mse,calls=calls,seconds=seconds,loss=a,gradient=b))
            if mse<best:
                best=mse;atomic_save(dict(config=cfg,step=step,mse=mse,model=net.state_dict()),checkpoint)
            atomic_save(dict(config=cfg,step=step,best=best,curve=curve,calls=calls,seconds=seconds,
                             model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,step,mse,flush=True);losses.clear();started=perf_counter()


def load(native,arm,seed):
    ck,last,_=paths(arm,seed)
    assert torch.load(last,map_location="cpu")["step"]==BUDGET
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    net.load_state_dict(torch.load(ck,map_location="cpu")["model"])
    return net.eval(),sha(ck)


def stem(arm,seed,action,extra):
    return f"{TAG}_replay_{arm}_{seed}_{action}_{'extra' if extra else 'dev'}"


def score(native,dev,arm,seed,action,extra):
    net,digest=load(native,arm,seed)
    w,p=evaluate(native,net,dev,arm,seed,200 if extra else 400,action,extra,True)
    for table,key in ((w,"windows"),(p,"parts")):
        table.assign(weight_sha256=digest).to_csv(R/f"{stem(arm,seed,action,extra)}_{key}.csv.gz",index=False)
    print(stem(arm,seed,action,extra),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=["normal"])
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    if a.task=="train":ds=Episodes("dipred","fit")
    for seed in a.seeds:
        if a.task=="train":schedule=[batch_plan(ds,seed),extension_plan(ds,seed)]
        for arm in a.arms:
            if a.task=="train":train(native,ds,dev,seed,arm,schedule)
            else:
                for action in a.actions:score(native,dev,arm,seed,action,a.extra)
