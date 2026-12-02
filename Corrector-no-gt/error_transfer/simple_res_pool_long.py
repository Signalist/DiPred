"""Check whether pooling survives another matched round of autonomous training."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, random_batch
from .simple_res_dynamics import BATCH,SCALE,STEPS,initial,issue,paths as simple_paths,validate
from .simple_res_correspondence import Correspondence,paths as pooled_paths

TAG="simple_res_pool_long"
ARMS=("simple","bag","pool_fixed","pool_mean","pool_wave","pool_fixed_mean","pool_shared","pool_magnitude")


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def build(arm,seed,native):
    return initial(seed) if arm=="simple" else Correspondence(seed,arm,native.std).cuda()


def extension_plan(train,seed):
    rng=np.random.default_rng(seed+7619)
    rows=[]
    for i in range(STEPS):
        batch=random_batch(train,rng,BATCH)
        n=3 if i%3==2 else 2
        burn=int(rng.integers(0,11-n))
        rows.append((batch,burn,n))
    return rows


def train_more(native,train,dev,arm,seed,plan):
    source=simple_paths if arm=="simple" else pooled_paths
    selected,parent,_=source(arm,seed)
    previous=torch.load(parent,map_location="cpu")
    assert previous["step"]==STEPS
    model=build(arm,seed,native)
    model.load_state_dict(previous["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=1e-5)
    opt.load_state_dict(previous["optimizer"])
    for group in opt.param_groups:
        group["lr"]=group["initial_lr"]=.0005
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    digest=hashlib.sha256(json.dumps([([(r["file"],r["start"]) for r in b],s,n) for b,s,n in plan]).encode()).hexdigest()
    cfg=dict(arm=arm,seed=seed,previous=sha(parent),source=sha(Path(__file__)),first_schedule=previous["config"]["schedule_sha256"],
             extra_schedule=digest,batch=BATCH,extra_steps=STEPS,lr=.0005,eta_min=.00002,
             steps_per_unroll=[2,2,3])
    selected_ck=torch.load(selected,map_location="cpu")
    best=selected_ck["validation"]["primary"]
    calls=previous["training_denoiser_samples"] if arm=="simple" else previous["calls"]
    seconds=0.;start_step=STEPS
    dst,resume,curve_path=paths(arm,seed)
    curve=[]
    if resume.is_file():
        state=torch.load(resume,map_location="cpu")
        if state["config"]["source"]=="cc74be90fd231475118a9bda0d495bded88309c3c5ee69238ffc1f77f23f45ad" and arm in ARMS[:5]:
            cfg["source"]=state["config"]["source"]
        assert state["config"]==cfg
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_step,best,calls,seconds,curve=(state[k] for k in ("step","best","calls","seconds","curve"))
    else:
        atomic_save(dict(config=cfg,step=selected_ck["step"],validation=selected_ck["validation"],model=selected_ck["model"]),dst)
    if start_step==2*STEPS:
        assert dst.is_file() and curve_path.is_file()
        return
    start=perf_counter();losses=[]
    for step in range(start_step+1,2*STEPS+1):
        batch,burn,n=plan[step-STEPS-1]
        seq=train.load(batch,20*(burn+n))
        h=seq[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):
                h,_=issue(model,native,h,"simple")
        loss=0.;opt.zero_grad(set_to_none=True)
        for j in range(n):
            h,_=issue(model,native,h,"simple")
            t=20*(1+burn+j)
            loss=loss+((h-seq[:,:,t:t+20])/SCALE).square().mean()/n
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        calls+=4*BATCH*(burn+n)
        losses.append((float(loss.detach()),float(g)))
        if step%(STEPS//3)==0:
            seconds+=perf_counter()-start
            stats=validate(model.eval(),native,dev,"simple")
            l,grad=np.mean(losses,axis=0);losses.clear()
            curve.append(dict(step=step,train_loss=l,grad_norm=grad,calls_total=calls,extra_seconds=seconds,**stats))
            if stats["primary"]<best:
                best=stats["primary"]
                atomic_save(dict(config=cfg,step=step,validation=stats,model=model.state_dict()),dst)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),curve=curve,
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),step=step,best=best,calls=calls,seconds=seconds),resume)
            print(seed,arm,step,stats["primary"],best,flush=True)
            model.train();start=perf_counter()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    native=Native()
    train,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in args.seeds:
        plan=extension_plan(train,seed)
        for arm in args.arms:
            train_more(native,train,dev,arm,seed,plan)
