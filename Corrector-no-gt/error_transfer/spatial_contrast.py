"""Test signed neighborhood updates of the two-time-mean contrast with 3,042 parameters."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from flow import CHECKPOINT,Native,sha
from .contrast_evolution import schedule_digest
from .contrast_evolution_score import components
from .data import ROOT,Episodes,groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .metrics import record
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import SCALE,STEPS,batch_plan
from .simple_res_dynamics_score import PERIODS
from .simple_res_pool_long import extension_plan,paths as pool_paths

TAG="spatial_contrast"
R=ROOT/"results"
ARMS=("signed","unsigned","local")
ACTIONS=("normal","reset","identity")
BUDGET=2*STEPS


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def neighbor(net,innovation):
    # The same coefficients already participate in the original grouped output convolution.
    kernel=net.head.net[-1].weight[:,2:4].mean((1,2))
    weight=(12.*kernel.flatten(1)).softmax(1).reshape(2,1,3,3)
    padded=F.pad(innovation.squeeze(2),(1,1,1,1),mode="replicate")
    return F.conv2d(padded,weight,groups=2).unsqueeze(2)


def release(native,net,h,previous,arm,action="normal"):
    read=[]
    def capture(k,d,g,m):
        read.append((d,g))
    # Collect the original intermediate gates from the actual one-draw forward graph.
    point=draw(native,h)
    net.observe=capture
    try:
        q=point+SCALE*net((h-native.mean)/native.std,(point-native.mean)/native.std)
    finally:net.observe=None
    d=.4*(point[:,:,:16]-h[:,:,:16]).mean(2,keepdim=True)
    if previous is None or action=="reset":return q.contiguous(),d,(q,point)
    change=d-previous
    if arm=="local" or action=="identity":
        update=change
    else:
        update=neighbor(net,change)
        if arm=="unsigned":
            update=torch.where(change>=0,update.abs(),-update.abs())
    gate=(read[0][1]-read[1][1])*read[0][0]*.25
    out=q+gate*update
    return out.contiguous(),d,(q,point)


@torch.inference_mode()
def evaluate(native,net,ds,arm,seed,H=200,extra=False,action="normal",details=False):
    cases=[dict(r,start=s) for r in ds.rows for s in (100,300,500)] if extra else ds.cases(H,"dev")
    trace=[];out=[];blocks=[];changes=[]
    def call(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(call)
    try:
        for batch in groups(cases,1 if details else 4):
            seq=ds.load(batch,H);h=seq[:,:,:20].contiguous();state=None;prev=None;errors=[]
            for t in range(0,H,20):
                trace.clear()
                h,state,(direct,raw)=release(native,net,h,state,arm,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if not details:
                    err=(h-y).square().mean((1,2,3,4)).tolist()
                    out.extend(dict(file=c["file"],condition=c["re"],t=t,mse=e) for c,e in zip(batch,err))
                    continue
                record(out,"dipred",seed,"dev",arm,batch,t,h,y);errors.append(h-y)
                e=(y-raw).mean(2);v=(h-raw).mean(2);q=(direct-raw).mean(2)
                c=batch[0]
                if prev is not None:
                    true_step=e-prev[0]
                    issued=v-prev[1]
                    no_update=q-prev[2]
                    for name,s in (("all",slice(None)),("upstream",slice(0,21)),
                                   ("middle",slice(21,43)),("downstream",slice(43,64))):
                        a,b,z=(v_[...,s] for v_ in (true_step,issued,no_update))
                        m=lambda w:float(w.square().mean())
                        changes.append(dict(file=c["file"],condition=c["re"],origin=c["start"],region=name,t=t,
                                            estimate_mse=m(a-b),direct_mse=m(a-z),unchanged_mse=m(a),
                                            gain_same_input=float(((direct-y).square()-(h-y).square())[...,s].mean())))
                prev=e,v,q
            if details:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=H:
                        blocks.append(dict(file=c["file"],condition=c["re"],origin=c["start"],lo=lo,hi=hi,
                                           **components(errors[(lo-1)//20:hi//20])))
    finally:hook.remove()
    return tuple(pd.DataFrame(v) for v in (out,blocks,changes))


def fit(n,ds,dev,arm,seed,plans):
    net=Correspondence(seed,"pool_fixed",n.std).cuda()
    ref=torch.load(pool_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    schedule=[schedule_digest(p) for p in plans]
    assert schedule==[ref["first_schedule"],ref["extra_schedule"]]
    cfg=dict(arm=arm,seed=seed,steps=BUDGET,schedule=schedule,source=sha(Path(__file__)),
             backbone=sha(CHECKPOINT),operator=sha(ROOT/"simple_res_velocity.py"),params=sum(p.numel() for p in net.parameters()))
    assert cfg["params"]==3042
    bestfile,end,curvefile=paths(arm,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    step0,best,seconds,calls,curve=0,np.inf,0.,0,[]
    if end.exists():
        c=torch.load(end,map_location="cpu");assert c["config"]==cfg
        net.load_state_dict(c["model"]);opt.load_state_dict(c["optimizer"]);sch.load_state_dict(c["scheduler"])
        torch.set_rng_state(c["rng"]);torch.cuda.set_rng_state_all(c["cuda_rng"])
        step0,best,seconds,calls,curve=(c[k] for k in ("step","best","seconds","calls","curve"))
    clock=perf_counter();log=[]
    for i in range(step0+1,BUDGET+1):
        if i==STEPS+1:
            for group in opt.param_groups:group["lr"]=group["initial_lr"]=.0005
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,length=plans[(i-1)//STEPS][(i-1)%STEPS]
        seq=ds.load(batch,20*(burn+length));h=seq[:,:,:20].contiguous();state=None
        with torch.no_grad():
            for _ in range(burn):h,state,_=release(n,net,h,state,arm)
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+length):
            h,state,_=release(n,net,h,state,arm)
            y=seq[:,:,20+20*j:40+20*j]
            loss=loss+((h-y)/SCALE).square().mean()/length
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        calls+=len(batch)*4*(burn+length);log.append((float(loss.detach()),float(grad)))
        if i%160==0:
            seconds+=perf_counter()-clock
            data,*_=evaluate(n,net,dev,arm,seed)
            mse=data.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
            l,g=np.mean(log,axis=0)
            curve.append(dict(step=i,mse=mse,calls=calls,seconds=seconds,loss=l,grad=g))
            if mse<best:
                best=mse;atomic_save(dict(config=cfg,model=net.state_dict(),step=i,mse=mse),bestfile)
            atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best,curve=curve,calls=calls,seconds=seconds,
                             optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,i,mse,flush=True);log.clear();clock=perf_counter()


def load(n,arm,seed):
    best,end,_=paths(arm,seed)
    assert torch.load(end,map_location="cpu")["step"]==BUDGET
    net=Correspondence(seed,"pool_fixed",n.std).cuda()
    net.load_state_dict(torch.load(best,map_location="cpu")["model"])
    return net.eval(),sha(best)


def stem(arm,seed,extra,action="normal"):
    return f"{TAG}_{arm}_{seed}_{'extra' if extra else 'dev'}_{action}"


def score(n,ds,arm,seed,extra,action):
    net,checksum=load(n,arm,seed)
    data=evaluate(n,net,ds,arm,seed,200 if extra else 400,extra,action,True)
    key=stem(arm,seed,extra,action)
    for z,name in zip(data,("windows","parts","changes")):
        z.assign(weight_sha256=checksum).to_csv(R/f"{key}_{name}.csv.gz",index=False)
    print(key,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["fit","score"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=["normal"]);p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    n=Native();dev=Episodes("dipred","dev")
    if a.task=="fit":ds=Episodes("dipred","fit")
    for seed in a.seeds:
        if a.task=="fit":plans=[batch_plan(ds,seed),extension_plan(ds,seed)]
        for arm in a.arms:
            if a.task=="fit":fit(n,ds,dev,arm,seed,plans)
            else:
                for action in a.actions:score(n,dev,arm,seed,a.extra,action)
