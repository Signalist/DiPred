"""Fit and score five-frame error evolution on each readout's own released histories."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save, random_batch
from .metrics import record
from .residual_change import ChangeHead, error_terms, files, measure
from .residual_change_data import TAG, segments, expand, observe
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE

STEPS = 320
ARMS = ("evolve","direct","reset","flat")
ACTIONS = ("normal","clear","unordered","mean_release")


def paths(arm,seed,width):
    stem=f"{TAG}_closed_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def release(pool,native,head,h,prev,action="normal"):
    q,x=observe(pool,native,h)
    state=prev
    if action=="clear":
        state=None
    if action=="unordered" and state is not None:
        state=state.flip((2,))
    value=head(x,state)
    output=value.mean(2,keepdim=True).expand_as(value) if action=="mean_release" else value
    return (q+SCALE*expand(output)).contiguous(),q,value


def build(arm,seed,width):
    selected=files(seed,arm,width)[0]
    c=torch.load(selected,map_location="cpu")
    head=ChangeHead(width,arm).to(device="cuda",memory_format=torch.channels_last_3d)
    head.load_state_dict(c["model"])
    return head,sha(selected)


@torch.inference_mode()
def assess(pool,native,head,dev,horizon,seed,arm,action,batch=1):
    rows=[];probes=[]
    cases=dev.cases(horizon,"dev")
    calls=[]
    def called(_,args):
        if not calls:assert not args[0].count_nonzero()
        calls.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        for episode in groups(cases,batch):
            seq=dev.load(episode,horizon)
            h=seq[:,:,:20].contiguous();prev=past=None
            for t in range(0,horizon,20):
                y=seq[:,:,20+t:40+t]
                calls.clear()
                h,q,v=release(pool,native,head,h,prev,action)
                assert calls==[99,66,33,0] and h.isfinite().all()
                record(rows,"dipred",seed,"dev",arm,episode,t,h,y)
                e=(y-q)/SCALE
                target=segments(e)
                terms=measure(v,target,prev,past,e.square().mean((1,2,3,4))).cpu().tolist()
                for r,values in zip(episode,terms):
                    probes.append(dict(file=r["file"],origin=r["start"],condition=r["re"],t=t,
                        **dict(zip(("base","gain","wave_gain","delta_energy","delta_error","level_energy",
                                    "level_error","delta_dot","step_energy"),values))))
                prev,past=v,target
    finally:
        hook.remove()
    return pd.DataFrame(rows),pd.DataFrame(probes)


def primary(rows):
    return rows[rows.t>=20].groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()


def train(pool,native,train,dev,seed,arm,width,plan,pool_sha):
    head,source=build(arm,seed,width)
    best_path,resume,curve_file=paths(arm,seed,width)
    signature=[([(r["file"],r["start"]) for r in batch],burn) for batch,burn in plan]
    cfg=dict(seed=seed,arm=arm,width=width,head=source,pool=pool_sha,code=sha(Path(__file__)),steps=STEPS,
             schedule=hashlib.sha256(json.dumps(signature).encode()).hexdigest())
    opt=torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    elapsed=0.;first=0;calls=0;curve=[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==cfg
        head.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,elapsed,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
    else:
        q,_=assess(pool,native,head,dev,200,seed,arm,"normal",4)
        best=primary(q)
        curve.append(dict(step=0,mse=best,calls=0,seconds=0.))
        atomic_save(dict(config=cfg,step=0,model=head.state_dict(),mse=best),best_path)
    clock=perf_counter();losses=[]
    for step in range(first+1,STEPS+1):
        batch,burn=plan[step-1]
        seq=train.load(batch,(burn+3)*20)
        h=seq[:,:,:20].contiguous();prev=past=None
        with torch.no_grad():
            for j in range(burn):
                h,q,prev=release(pool,native,head,h,prev)
                past=segments((seq[:,:,20+20*j:40+20*j]-q)/SCALE)
        opt.zero_grad(set_to_none=True)
        loss=0.
        for j in range(burn,burn+3):
            y=seq[:,:,20+20*j:40+20*j]
            h,q,v=release(pool,native,head,h,prev)
            target=segments((y-q)/SCALE)
            _,delta=error_terms(v,target,prev,past)
            loss=loss+(((h-y)/SCALE).square().mean()+.5*delta)/3
            prev,past=v,target
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        calls+=4*len(batch)*(burn+3)
        if step%160==0:
            elapsed+=perf_counter()-clock
            q,_=assess(pool,native,head,dev,200,seed,arm,"normal",4)
            value=primary(q)
            curve.append(dict(step=step,mse=value,train_loss=np.mean(losses),calls=calls,seconds=elapsed))
            losses.clear()
            if value<best:
                best=value
                atomic_save(dict(config=cfg,step=step,model=head.state_dict(),mse=best),best_path)
            atomic_save(dict(config=cfg,step=step,best=best,seconds=elapsed,calls=calls,curve=curve,
                             model=head.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_file,index=False)
            print("autonomous train",seed,arm,step,value,best,flush=True)
            clock=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--stage",choices=("common","closed"),default="closed")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=["normal"])
    p.add_argument("--width",type=int,default=12)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    a=p.parse_args()
    dev=Episodes("dipred","dev")
    native=Native()
    if a.task=="fit":train_data=Episodes("dipred","fit")
    for seed in a.seeds:
        pool,poolsha=load("long_pool_fixed",seed,native)
        pool.requires_grad_(False)
        if a.task=="fit":
            rng=np.random.default_rng(seed+11251)
            plan=[(random_batch(train_data,rng,4),int(rng.integers(0,8))) for _ in range(STEPS)]
        for arm in a.arms:
            if a.task=="fit":
                train(pool,native,train_data,dev,seed,arm,a.width,plan,poolsha)
                continue
            net,sha_head=build(arm,seed,a.width)
            if a.stage=="closed":
                selected,end,_=paths(arm,seed,a.width)
                assert torch.load(end,map_location="cpu")["step"]==STEPS
                net.load_state_dict(torch.load(selected,map_location="cpu")["model"]);sha_head=sha(selected)
            for action in a.actions:
                d,m=assess(pool,native,net,dev,400,seed,arm,action)
                stem=ROOT/"results"/f"{TAG}_{a.stage}_{arm}_w{a.width}_{seed}_{action}"
                for frame,kind in ((d,"windows"),(m,"probes")):
                    frame.assign(weight_sha256=sha_head,pool_sha256=poolsha).to_csv(str(stem)+"_"+kind+".csv.gz",index=False)
                print("released",a.stage,seed,arm,action,flush=True)
