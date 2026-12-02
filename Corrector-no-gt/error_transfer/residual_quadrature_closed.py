"""Train and compare correction phase on each policy's own velocity history."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .contrast_evolution_score import components
from .data import Episodes,ROOT,groups
from .full_residual_train import atomic_save,random_batch
from .metrics import record
from .residual_change_data import segments
from .residual_quadrature import ARMS,STEPS as PRETRAIN,build,files
from .residual_quadrature_data import TAG,R,fields
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS

STEPS=240
ACTIONS=("normal","reset","no_phase","reverse")


def paths(arm,seed,width):
    key=f"{TAG}_closed_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(key+".pt"),ROOT/"weights"/(key+"_resume.pt"),R/(key+"_curve.csv")


def read(arm,seed,width,stage):
    source,end,_=(files if stage=="common" else paths)(arm,seed,width)
    ck=torch.load(source,map_location="cpu");assert torch.load(end,map_location="cpu")["step"]==(PRETRAIN if stage=="common" else STEPS)
    net=build(width,arm,seed);net.load_state_dict(ck["model"])
    return net.eval(),sha(source),ck["config"]


def release(native,pool,net,h,state,action="normal"):
    q,x,w=fields(native,pool,h)
    corr,state,coeff=net(segments(x),w,state,action)
    return (q+SCALE*corr).contiguous(),state,q,coeff


def plan(ds,seed):
    rng=np.random.default_rng(seed+5489)
    return [(random_batch(ds,rng,3),int(rng.integers(0,8))) for _ in range(STEPS)]


@torch.inference_mode()
def assess(native,pool,net,dev,arm,seed,H=200,extra=False,action="normal",detail=False):
    cases=[dict(r,start=s) for r in dev.rows for s in (100,300,500)] if extra else dev.cases(H,"dev")
    trace=[];rows=[];parts=[];waves=[]
    def count(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    token=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(cases,1 if detail else 4):
            seq=dev.load(batch,H);h=seq[:,:,:20].contiguous();state=None;errors=[]
            for t in range(0,H,20):
                trace.clear();h,state,q,(a,b)=release(native,pool,net,h,state,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t];e=h-y
                if detail:
                    record(rows,"dipred",seed,"dev",arm,batch,t,h,y);errors.append(e)
                    c=batch[0];ref=q-y
                    waves.append(dict(file=c["file"],condition=c["re"],origin=c["start"],t=t,
                                      change_mse=float(e.diff(dim=2).square().mean()),
                                      q_change_mse=float(ref.diff(dim=2).square().mean()),
                                      phase_amp=float(b.square().mean().sqrt()),
                                      in_phase_amp=float(a.square().mean().sqrt())))
                else:
                    rows.extend(dict(file=c["file"],condition=c["re"],t=t,mse=e)
                                 for c,e in zip(batch,e.square().mean((1,2,3,4)).tolist()))
            if detail:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=H:
                        parts.append(dict(file=c["file"],origin=c["start"],condition=c["re"],lo=lo,hi=hi,
                                          **components(errors[(lo-1)//20:hi//20])))
    finally:token.remove()
    return tuple(pd.DataFrame(z) for z in (rows,parts,waves))


def train(native,pool,ps,ds,dev,arm,seed,width,program):
    head,source,init=read(arm,seed,width,"common")
    assert init["pool"]==ps
    bestfile,end,curvefile=paths(arm,seed,width)
    cfg=dict(arm=arm,seed=seed,width=width,source=sha(Path(__file__)),upstream=source,pool=ps,
             steps=STEPS,params=init["params"],plan=hashlib.sha256(json.dumps(
                 [([(r["file"],r["start"]) for r in batch],burn) for batch,burn in program]).encode()).hexdigest())
    opt=torch.optim.AdamW(head.parameters(),lr=.00035,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    first,best,seconds,calls,curve=0,np.inf,0.,0,[]
    if end.exists():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        head.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,seconds,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
    def select(i):
        nonlocal best
        df,*_=assess(native,pool,head,dev,arm,seed)
        mse=df.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        if mse<best:
            best=mse;atomic_save(dict(config=cfg,step=i,mse=mse,model=head.state_dict()),bestfile)
        return mse
    if not first:curve.append(dict(step=0,mse=select(0),calls=0,seconds=0.))
    started=perf_counter();losses=[]
    for i in range(first+1,STEPS+1):
        batch,burn=program[i-1];seq=ds.load(batch,20*(burn+3))
        h=seq[:,:,:20].contiguous();state=None
        with torch.no_grad():
            for _ in range(burn):h,state,*_=release(native,pool,head,h,state)
        opt.zero_grad(set_to_none=True);total=0.
        for j in range(burn,burn+3):
            h,state,*_=release(native,pool,head,h,state)
            e=(h-seq[:,:,20+20*j:40+20*j])/SCALE
            total=total+(e.square().mean()+.25*segments(e).diff(dim=2).square().mean())/3
        total.backward();gn=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step();calls+=4*len(batch)*(burn+3)
        losses.append((float(total.detach()),float(gn)))
        if i%120==0:
            seconds+=perf_counter()-started
            m=select(i);l,g=np.mean(losses,axis=0)
            curve.append(dict(step=i,mse=m,calls=calls,seconds=seconds,loss=l,grad=g))
            atomic_save(dict(config=cfg,model=head.state_dict(),step=i,best=best,seconds=seconds,calls=calls,curve=curve,
                             optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("closed",seed,arm,width,i,m,flush=True)
            losses.clear();started=perf_counter()


def stem(arm,seed,width,stage,extra,action):
    return f"{TAG}_replay_{stage}_{arm}_w{width}_{seed}_{'extra' if extra else 'dev'}_{action}"


def score(native,pool,ps,dev,arm,seed,width,stage,extra,action):
    net,digest,cfg=read(arm,seed,width,stage);assert cfg["pool"]==ps
    data=assess(native,pool,net,dev,arm,seed,200 if extra else 400,extra,action,True)
    key=stem(arm,seed,width,stage,extra,action)
    for d, what in zip(data,("windows","parts","phase")):
        d.assign(head_sha256=digest,pool_sha256=ps).to_csv(R/f"{key}_{what}.csv.gz",index=False)
    print(key,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("train","score"))
    p.add_argument("--width",type=int,default=12);p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=["normal"]);p.add_argument("--extra",action="store_true")
    p.add_argument("--stage",choices=("common","closed"),default="closed")
    a=p.parse_args();native=Native();dev=Episodes("dipred","dev")
    if a.task=="train":ds=Episodes("dipred","fit")
    for seed in a.seeds:
        pool,ps=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
        if a.task=="train":schedule=plan(ds,seed)
        for arm in a.arms:
            if a.task=="train":train(native,pool,ps,ds,dev,arm,seed,a.width,schedule)
            else:
                for mode in a.actions:score(native,pool,ps,dev,arm,seed,a.width,a.stage,a.extra,mode)
