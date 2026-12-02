"""Learn where to sample earlier physical velocity frames, with an original-size Simple head."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .field_warp import warp
from .full_residual_train import atomic_save
from .simple_res_dynamics import BATCH, SCALE, STEPS, batch_plan, initial, issue, paths as direct_paths, validate

TAG = "simple_res_correspondence"
ARMS = ("moving", "fixed", "bag", "same_frame")
POOL_ARMS = ("pool_fixed","pool_mean","pool_wave","trend","unsigned_trend")
ORIGINAL_SOURCE = "2bf771706dac4ee3f8bcf83d9e1ec945e6c59e292c7c129b975f8ce5e3864cfe"
LAGS = (4, 20)
RADII = (4., 12.)


def sources(history, point, arm):
    if arm=="same_frame":
        return point,point
    timeline=torch.cat((history,point),2)
    frames=[timeline[:,:,20-lag:40-lag] for lag in LAGS]
    if arm=="bag":
        frames=[v.mean(2,keepdim=True).expand_as(v) for v in frames]
    return frames


class Correspondence(nn.Module):
    def __init__(self,seed,arm,std):
        super().__init__()
        self.head=initial(seed)
        self.arm=arm
        self.register_buffer("physical_units",std.detach().clone()/SCALE)
        self.observe=None

    def forward(self,h,p):
        x=torch.cat((h,p),1).contiguous(memory_format=torch.channels_last_3d)
        hidden=self.head.net[:4](x)
        output=self.head.net[4]
        # Four pairs of outputs, each reading two hidden channels. Summing them
        # restores the original dense 8-to-2 convolution, including its one bias.
        kernel=output.weight.reshape(2,4,2,3,3,3).transpose(0,1).reshape(8,2,3,3,3)
        pairs=F.conv3d(hidden,kernel,padding=1,groups=4).unflatten(1,(4,2))
        direct=pairs.sum(1)+output.bias.view(1,2,1,1,1)
        shift=pairs[:,1].tanh()
        velocity=sources(h,p,self.arm)
        if self.arm in POOL_ARMS:
            pooled=[]
            for v in velocity:
                mean=v.mean(2,keepdim=True)
                if self.arm in ("trend","unsigned_trend"):
                    change=v[:,:,10:].mean(2,keepdim=True)-v[:,:,:10].mean(2,keepdim=True)
                    if self.arm=="unsigned_trend":
                        change=change.abs()
                    coefficient=hidden[:,6:8].tanh()
                    mean=mean+(coefficient-coefficient.mean(2,keepdim=True))*change
                pooled.append(mean.expand_as(v))
            velocity=pooled
        result=direct
        for k,(radius,v) in enumerate(zip(RADII,velocity)):
            displacement=radius*shift
            sampled=v if self.arm in ("fixed","pool_fixed") else warp(v,displacement)
            gain=pairs[:,k+2].tanh()
            message=gain*(sampled-p)*self.physical_units
            if self.arm=="pool_mean":
                message=message.mean(2,keepdim=True).expand_as(message)
            elif self.arm=="pool_wave":
                message=message-message.mean(2,keepdim=True)
            result=result+message
            if self.observe is not None:
                self.observe(k,displacement,gain,message)
        return result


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
             code=sha(Path(__file__)),lags=LAGS,radii=RADII,physical_scale=SCALE)
    dst,resume,curve_path=paths(arm,seed)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=.00002)
    first,best,calls,seconds=0,float("inf"),0,0.
    curve=[];losses=[]
    if resume.is_file():
        ck=torch.load(resume,map_location="cpu")
        # The first four operators were trained before adding the pooled controls.
        # Their frozen source is retained at commit 3cbe832.
        if arm in ARMS and ck["config"]["code"]==ORIGINAL_SOURCE:
            cfg["code"]=ORIGINAL_SOURCE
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
