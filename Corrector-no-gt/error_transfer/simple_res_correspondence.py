"""Learn where to sample earlier physical velocity frames, with an original-size Simple head."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .field_warp import warp
from .simple_res_velocity import LAGS, RADII, POOL_ARMS, VelocityCorrespondence, sources
from .full_residual_train import atomic_save
from .simple_res_dynamics import BATCH, SCALE, STEPS, batch_plan, initial, issue, paths as direct_paths, validate

TAG = "simple_res_correspondence"
ARMS = ("moving", "fixed", "bag", "same_frame")
ORIGINAL_SOURCE = "2bf771706dac4ee3f8bcf83d9e1ec945e6c59e292c7c129b975f8ce5e3864cfe"
POOLED_SOURCE = "b96286b9db136774ff0e58bca52d8baf39958ba5e703c129d27069c4e6a688d7"


def Correspondence(seed,arm,std):
    return VelocityCorrespondence(initial(seed),arm,std,SCALE)


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def fit(train,dev,native,plan,arm,seed):
    seed_config=torch.load(direct_paths("simple",seed)[0],map_location="cpu")["config"]
    signature=[[[(r["file"],r["start"]) for r in rows],burn,n] for rows,burn,n in plan]
    signature=hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    assert seed_config["schedule_sha256"]==signature and seed_config["backbone"]==sha(CHECKPOINT)
    model=Correspondence(seed,arm,native.std).cuda()
    assert sum(q.numel() for q in model.parameters())==3042
    cfg=dict(seed=seed,arm=arm,updates=STEPS,batch=BATCH,schedule_sha256=signature,backbone=sha(CHECKPOINT),
             code=sha(Path(__file__)),operator_code=sha(ROOT/"simple_res_velocity.py"),lags=LAGS,radii=RADII,physical_scale=SCALE)
    dst,resume,curve_path=paths(arm,seed)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=.00002)
    first,best,calls,seconds=0,float("inf"),0,0.
    curve=[];losses=[]
    if resume.is_file():
        ck=torch.load(resume,map_location="cpu")
        # The original heads and pooled controls share this training algorithm;
        # their checksummed implementations are preserved in the repository.
        old=ck["config"]["code"]
        if ((arm in ARMS and old==ORIGINAL_SOURCE) or
                (arm in POOL_ARMS[:5] and old==POOLED_SOURCE)):
            cfg.pop("operator_code")
            cfg["code"]=old
        if arm in POOL_ARMS[:7] and ck["config"].get("operator_code")=="0bba05bf1ba1f7668467585b0b799865357f275750b6ca1fda062b3c39aaaa05":
            if old=="ce6604091e3b717151439f63ebfafaba934de31da26d4eeca70cb9246527f058":
                cfg["code"]=old
                cfg["operator_code"]=ck["config"]["operator_code"]
        assert ck["config"]==cfg
        model.load_state_dict(ck["model"]);optim.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,calls,seconds,curve=(ck[k] for k in ("step","best","calls","seconds","curve"))
        if first==STEPS:
            assert dst.is_file() and curve_path.is_file()
            return
    start=perf_counter()
    for step in range(first+1,STEPS+1):
        rows,burn,n=plan[step-1]
        seq=train.load(rows,20*(burn+n))
        h=seq[:,:,:20].contiguous()
        with torch.no_grad():
            for _ in range(burn):
                h,_=issue(model,native,h,"simple")
        optim.zero_grad(set_to_none=True)
        loss=0.
        for j in range(n):
            h,_=issue(model,native,h,"simple")
            t=20*(1+burn+j)
            loss=loss+((h-seq[:,:,t:t+20])/SCALE).square().mean()/n
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step();sched.step()
        calls+=4*BATCH*(burn+n)
        losses.append((float(loss.detach()),float(grad)))
        if step%(STEPS//3)==0:
            seconds+=perf_counter()-start
            stats=validate(model.eval(),native,dev,"simple")
            loss_mean,grad_mean=np.mean(losses,axis=0)
            curve.append(dict(step=step,train_loss=loss_mean,grad_norm=grad_mean,calls=calls,seconds=seconds,**stats))
            losses.clear()
            if stats["primary"]<best:
                best=stats["primary"]
                atomic_save(dict(config=cfg,model=model.state_dict(),step=step,validation=stats),dst)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            atomic_save(dict(config=cfg,model=model.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),
                        step=step,best=best,calls=calls,seconds=seconds,curve=curve,
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            print(seed,arm,step,best,flush=True)
            start=perf_counter()
            model.train()


def audit(native):
    t=torch.arange(40,device="cuda").float().reshape(1,1,40,1,1)
    h,p=t[:,:,:20],t[:,:,20:]
    for lag,v in zip(LAGS,sources(h,p,"moving")):
        assert torch.equal(v,p-lag)
    x=torch.arange(10,device="cuda").float().reshape(1,1,1,1,10).expand(1,2,20,4,10)
    shift=torch.ones_like(x)
    shift[:,1]=0
    sub=warp(x,shift*.375)
    assert torch.allclose(sub[:,:,:,:,:-1],x[:,:,:,:,:-1]+.375,atol=1e-6)
    model=Correspondence(42,"moving",native.std).cuda()
    torch.manual_seed(924)
    h,p=[torch.randn(1,2,20,32,64,device="cuda") for _ in range(2)]
    with torch.no_grad():
        for arm in (*ARMS,*POOL_ARMS):
            model.arm=arm
            assert model(h,p).count_nonzero()==0
        model.head.net[4].weight.normal_(std=.05)
    model.arm="moving"
    torch.manual_seed(52)
    eps=torch.randn_like(p)*.03
    # Physical-time messages depend on learned spatial offsets under direct supervision.
    grads=[]
    def observe(k,d,g,m):
        d.retain_grad()
        grads.append(d)
    model.observe=observe
    (model(h,p)*eps).sum().backward()
    norms=[float(d.grad.norm()) for d in grads]
    assert min(norms)>0
    return dict(zero_head_matches_native=True,lag_alignment=True,subpixel_shift=True,offset_gradient_norm=norms)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arms",nargs="+",choices=(*ARMS,*POOL_ARMS),default=(*ARMS,*POOL_ARMS))
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=parser.parse_args()
    native=Native()
    checks=audit(native)
    (ROOT/"results"/(TAG+"_audit.json")).write_text(json.dumps(checks,indent=2)+"\n")
    train,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in args.seeds:
        plan=batch_plan(train,seed)
        for arm in args.arms:
            fit(train,dev,native,plan,arm,seed)
