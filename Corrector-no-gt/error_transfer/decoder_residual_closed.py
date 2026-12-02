"""Fine-tune and score equal-size DiPred readouts on autonomous histories."""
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
from .data import ROOT,Episodes,groups
from .decoder_residual import paths as source_paths, build, STEPS as COMMON_STEPS
from .decoder_residual_data import ARMS,TAG,observe
from .full_residual_train import atomic_save, random_batch
from .metrics import record
from .residual_change_data import expand,segments
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS

STEPS=240
R=ROOT/"results"


def paths(arm,seed,width):
    stem=f"{TAG}_closed_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def trained(arm,seed,width,stage):
    best,last,_=(source_paths if stage=="common" else paths)(arm,seed,width)
    assert torch.load(last,map_location="cpu")["step"]==(COMMON_STEPS if stage=="common" else STEPS)
    ck=torch.load(best,map_location="cpu")
    state=ck["model"]
    net=build(width,seed,state["center"],state["std"])
    net.load_state_dict(state)
    return net.eval(),sha(best),ck["config"]


def release(native,pool,head,h,arm,action="normal"):
    q,x,aux=observe(native,pool,h,arm)
    if action=="early":
        aux=aux[:,:1].expand_as(aux)
    elif action=="late":
        aux=aux[:,1:].expand_as(aux)
    v=head(x,aux)
    if action=="mean":
        v=v.mean(2,keepdim=True).expand_as(v)
    return (q+SCALE*expand(v)).contiguous(), q, v


def plans(ds,seed):
    rng=np.random.default_rng(seed+3213)
    return [(random_batch(ds,rng,4),int(rng.integers(0,8))) for _ in range(STEPS)]


@torch.inference_mode()
def score_native(net,native,pool,ds,arm,seed,horizon,action="normal",extra=False,full=False):
    cases=([dict(r,start=o) for r in ds.rows for o in (100,300,500)] if extra else ds.cases(horizon,"dev"))
    rows=[];parts=[];directions=[];trace=[]
    def count(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(cases,1 if full else 4):
            seq=ds.load(batch,horizon)
            h=seq[:,:,:20].contiguous();errors=[];previous=None
            for t in range(0,horizon,20):
                trace.clear()
                h,q,v=release(native,pool,net,h,arm,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                err=h-y
                if not full:
                    rows.extend(dict(file=r["file"],condition=r["re"],t=t,mse=m)
                                for r,m in zip(batch,err.square().mean((1,2,3,4)).tolist()))
                    continue
                record(rows,"dipred",seed,"dev",arm,batch,t,h,y)
                errors.append(err)
                target=segments((y-q)/SCALE)
                delta=target.diff(dim=2)
                pred=v.diff(dim=2)
                weights=delta.square()
                large=weights*(weights>=weights.mean())
                vals=dict(target_energy=float(weights.mean()),change_mse=float((pred-delta).square().mean()),
                          large_total=float(large.mean()),large_same_sign=float((large*(delta*pred>0)).mean()))
                if previous is not None:
                    dy=target[:,:,:1]-previous[0]
                    dp=v[:,:,:1]-previous[1]
                    vals.update(boundary_energy=float(dy.square().mean()),boundary_mse=float((dp-dy).square().mean()))
                previous=target[:,:,-1:],v[:,:,-1:]
                c=batch[0]
                directions.append(dict(file=c["file"],condition=c["re"],origin=c["start"],t=t,**vals))
            if full:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=horizon:
                        parts.append(dict(file=c["file"],condition=c["re"],origin=c["start"],lo=lo,hi=hi,
                                          **components(errors[(lo-1)//20:hi//20])))
    finally:
        hook.remove()
    return tuple(pd.DataFrame(x) for x in (rows,parts,directions))


def train(arm,seed,width,native,pool,poolsha,ds,dev,schedule):
    head,parent,cfg=trained(arm,seed,width,"common")
    assert cfg["pool"]==poolsha
    bestfile,last,curvefile=paths(arm,seed,width)
    run=dict(seed=seed,width=width,arm=arm,source=sha(Path(__file__)),observation=sha(ROOT/"decoder_residual_data.py"),
             pool=poolsha,parent=parent,steps=STEPS,params=cfg["params"],source_plan=cfg["plan"],
             schedule=hashlib.sha256(json.dumps([([(x["file"],x["start"]) for x in b],i) for b,i in schedule]).encode()).hexdigest())
    opt=torch.optim.AdamW(head.parameters(),lr=.00035,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,elapsed,calls,curve=0,np.inf,0.,0,[]
    if last.exists():
        ck=torch.load(last,map_location="cpu");assert ck["config"]==run
        head.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,elapsed,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
    def select(step):
        nonlocal best
        d,*_=score_native(head,native,pool,dev,arm,seed,200)
        m=d.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        if m<best:
            best=m;atomic_save(dict(config=run,step=step,mse=m,model=head.state_dict()),bestfile)
        return m
    if first==0:curve.append(dict(step=0,mse=select(0),seconds=0.,calls=0))
    t=perf_counter();losses=[]
    for i in range(first+1,STEPS+1):
        batch,burn=schedule[i-1];seq=ds.load(batch,(burn+3)*20);h=seq[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):h,_,_=release(native,pool,head,h,arm)
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+3):
            h,_,_=release(native,pool,head,h,arm)
            y=seq[:,:,20+20*j:40+20*j];error=(h-y)/SCALE
            loss=loss+(error.square().mean()+.5*segments(error).diff(dim=2).square().mean())/3
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step();calls+=4*len(batch)*(burn+3)
        losses.append((float(loss.detach()),float(grad)))
        if i%120==0:
            elapsed+=perf_counter()-t
            eval_mse=select(i)
            train_mse,grad=np.mean(losses,axis=0)
            curve.append(dict(step=i,mse=eval_mse,seconds=elapsed,calls=calls,loss=train_mse,grad=grad))
            atomic_save(dict(config=run,model=head.state_dict(),step=i,best=best,seconds=elapsed,calls=calls,curve=curve,
                             optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("closed",seed,arm,width,i,eval_mse,flush=True)
            losses.clear();t=perf_counter()


def stem(arm,seed,width,stage,action,extra):
    return f"{TAG}_replay_{stage}_{arm}_w{width}_{seed}_{action}_{'extra' if extra else 'dev'}"


def score(arm,seed,width,stage,action,extra,native,pool,ps,dev):
    head,hs,cfg=trained(arm,seed,width,stage)
    assert cfg["pool"]==ps
    rows=score_native(head,native,pool,dev,arm,seed,200 if extra else 400,action,extra,True)
    key=stem(arm,seed,width,stage,action,extra)
    for z,kind in zip(rows,("windows","parts","directions")):
        z.assign(head_sha256=hs,pool_sha256=ps).to_csv(R/f"{key}_{kind}.csv.gz",index=False)
    print(key,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--stage",choices=("common","closed"),default="closed")
    p.add_argument("--width",type=int,default=16)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=("normal","early","late","mean"),default=["normal"])
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    if a.task=="train":ds=Episodes("dipred","fit")
    for seed in a.seeds:
        pool,ps=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
        if a.task=="train":schedule=plans(ds,seed)
        for arm in a.arms:
            if a.task=="train":train(arm,seed,a.width,native,pool,ps,ds,dev,schedule)
            else:
                for action in a.actions:score(arm,seed,a.width,a.stage,action,a.extra,native,pool,ps,dev)
