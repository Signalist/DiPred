"""Predict signed residual changes from deterministically observed denoising stages."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, sha
from .data import ROOT
from .full_residual_train import atomic_save
from .joint_stage_trajectory import LABELS, SIDE, paths as stage_paths
from .parent_error_state import BATCH, SEEDS, STEPS, mean_sq, oscillation, schedule
from .parent_error_trajectory import paths as velocity_paths

TAG="joint_stage_readout"
ARMS=("ordered","shuffled","final")
WIDTHS=(12,24)
R=ROOT/"results"
LAG=4


def read_cache(path, meta):
    manifest=json.loads(meta.read_text())
    assert manifest["sha256"]==sha(path)
    data=torch.load(path,map_location="cpu")
    assert data["config"]==manifest["config"]
    return data,manifest["sha256"]


def spatial_mean(v):
    return F.avg_pool3d(v.flatten(0,1).float(),(1,SIDE,SIDE)).unflatten(0,v.shape[:2])


class Bank:
    def __init__(self, seed, role, std):
        stage,self.stage_digest=read_cache(*stage_paths(seed,role))
        velocity,self.velocity_digest=read_cache(*velocity_paths(seed,role))
        self.cases=velocity["config"]["rows"]
        assert self.cases==stage["config"]["cases"]
        assert stage["config"]["labels"]==list(LABELS)
        assert stage["config"]["reach"]==velocity["config"]["reach_model_sha256"]
        self.scale=velocity["config"]["scale"]
        self.std=std/self.scale
        self.states=stage["stages"].cuda()
        self.correction=spatial_mean(velocity["correction"]).cuda()
        e=velocity["error"]
        self.error=spatial_mean(e).cuda()
        self.baseline=stage["baseline"].cuda()
        self.baseline_wave=oscillation(e.flatten(0,1)).square().mean((1,2,3,4)).unflatten(0,e.shape[:2]).cuda()
        self.baseline_diff=(e[:,:,:,LAG:]-e[:,:,:,:-LAG]).square().mean((2,3,4,5)).cuda()
        torch.testing.assert_close(stage["baseline"],velocity["mse"]/self.scale**2,atol=2e-6,rtol=2e-5)
        rng=np.random.default_rng(2063+seed)
        shape=(len(self.cases),10,3)
        self.permutation=torch.as_tensor(rng.random(shape).argsort(axis=2),device="cuda")

    def batch(self, ids, j, arm):
        states=self.states[ids,j].float()
        current=states[:,-1]
        previous=self.states[ids,j-1,-1].float()+self.correction[ids,j-1]/self.std
        applied=self.correction[ids,j]
        if arm=="final":
            # Early-clean channels are replaced by 1, 2 and 3 physical lead differences.
            t=torch.arange(20,device=current.device)
            delta=torch.stack([current-current.index_select(2,(t-i).clamp_min(0)) for i in (1,2,3)],dim=1)
        else:
            delta=states.diff(dim=1)
            if arm=="shuffled":
                ix=self.permutation[ids,j].view(-1,3,1,1,1,1).expand_as(delta)
                delta=delta.gather(1,ix)
        delta=delta*self.std.unsqueeze(1)
        past=delta.index_select(3,(torch.arange(20,device=delta.device)-LAG).clamp_min(0))
        same=vector_relations(delta,past)
        successive=vector_relations(delta[:,:-1],past[:,1:])
        directions=torch.cat((delta.tanh(),same,successive),dim=1).flatten(1,2)
        x=torch.cat((previous,current,applied,directions),dim=1)
        return x,self.error[ids,j],self.baseline[ids,j],self.baseline_wave[ids,j],self.baseline_diff[ids,j]


def vector_relations(a,b):
    dot=(a*b).sum(2)
    orient=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
    energy=(a.square().sum(2)*b.square().sum(2)).sqrt()+.01
    return torch.stack((dot/energy,orient/energy),dim=2)


def build(seed,width):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m=nn.Sequential(nn.Conv3d(22,width,3,padding=1),nn.SiLU(),
                    nn.Conv3d(width,width,3,dilation=(2,1,1),padding=(2,1,1)),nn.SiLU(),
                    nn.Conv3d(width,2,1)).to(device="cuda",memory_format=torch.channels_last_3d)
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def delta(value):
    return value[:,:,LAG:]-value[:,:,:-LAG]


def paths(seed,width,arm):
    stem=f"{TAG}_{seed}_w{width}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


@torch.inference_mode()
def evaluate(net,bank,arm):
    rows=[]
    for j in range(1,10):
        for ids in torch.arange(len(bank.cases),device="cuda").split(12):
            x,e,field,wave,change=bank.batch(ids,j,arm)
            y=net(x.contiguous(memory_format=torch.channels_last_3d))
            estimates=(y,oscillation(y),delta(y))
            targets=(e,oscillation(e),delta(e))
            reduction=[(2*a*b-a.square()).mean((1,2,3,4)) for a,b in zip(estimates,targets)]
            # On expanded tile-constant predictions this is the exact MSE change.
            output=torch.stack((field,wave,change,*reduction),dim=1).tolist()
            for i,value in zip(ids.tolist(),output):
                file,origin,re=bank.cases[i]
                rows.append(dict(file=file,origin=origin,condition=re,t=20*j,**dict(zip(
                    ("baseline","baseline_wave","baseline_change","gain","gain_wave","gain_change"),value))))
    return pd.DataFrame(rows)


def metrics(rows):
    fields=["baseline","baseline_wave","baseline_change","gain","gain_wave","gain_change"]
    v=rows.groupby(["condition","file"])[fields].mean().groupby(level=0).mean().mean()
    return dict(mse=v.baseline-v.gain,gain_pct=100*v.gain/v.baseline,
                within_pp=100*v.gain_wave/v.baseline,change_gain_pct=100*v.gain_change/v.baseline_change)


def train(seed,width,arm,fit,dev):
    plan=schedule(fit,seed)
    net=build(seed,width)
    config=dict(seed=seed,width=width,arm=arm,steps=STEPS,batch=BATCH,lag=LAG,
                code=sha(Path(__file__)),fit_stage=fit.stage_digest,fit_velocity=fit.velocity_digest,
                dev_stage=dev.stage_digest,dev_velocity=dev.velocity_digest,
                parameters=sum(p.numel() for p in net.parameters()),
                schedule=hashlib.sha256(np.stack([np.stack(p) for p in plan]).tobytes()).hexdigest())
    chosen,resume,curvefile=paths(seed,width,arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1.e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    start,best,elapsed,curve=0,np.inf,0.,[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        lr.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start,best,elapsed,curve=[ck[k] for k in ("step","best","seconds","curve")]
    clock=perf_counter()
    log=[]
    for step,(ids,j) in enumerate(plan[start:],start+1):
        x,e,*_=fit.batch(torch.as_tensor(ids,device="cuda"),torch.as_tensor(j,device="cuda"),arm)
        opt.zero_grad(set_to_none=True)
        error=net(x.contiguous(memory_format=torch.channels_last_3d))-e
        loss=error.square().mean()+delta(error).square().mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        log.append((float(loss.detach()),float(grad)))
        if step%80==0:
            elapsed+=perf_counter()-clock
            result=metrics(evaluate(net,dev,arm))
            l,g=np.mean(log,axis=0)
            curve.append(dict(step=step,seconds=elapsed,loss=l,grad=g,**result))
            if result["mse"]<best:
                best=result["mse"]
                atomic_save(dict(config=config,step=step,model=net.state_dict(),metric=result),chosen)
            atomic_save(dict(config=config,step=step,best=best,seconds=elapsed,curve=curve,
                             model=net.state_dict(),optimizer=opt.state_dict(),scheduler=lr.state_dict(),
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,width,arm,step,result,flush=True)
            log.clear()
            clock=perf_counter()


def score(seed,width,arm,bank,role):
    chosen,resume,_=paths(seed,width,arm)
    saved=torch.load(chosen,map_location="cpu")
    end=torch.load(resume,map_location="cpu")
    assert end["step"]==STEPS and saved["step"]==min(end["curve"],key=lambda v:v["mse"])["step"]
    assert saved["config"][role+"_stage"]==bank.stage_digest
    net=build(seed,width)
    net.load_state_dict(saved["model"])
    frame=evaluate(net,bank,arm).assign(weight_sha256=sha(chosen),arm=arm,seed=seed,width=width,role=role)
    frame.to_csv(R/f"{TAG}_{seed}_w{width}_{arm}_{role}.csv.gz",index=False)
    print(seed,width,arm,role,metrics(frame),flush=True)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--widths",nargs="+",type=int,default=WIDTHS)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    for seed in a.seeds:
        fit,dev=[Bank(seed,role,std) for role in ("fit","dev")]
        for width in a.widths:
            for arm in a.arms:
                if a.task=="train":
                    train(seed,width,arm,fit,dev)
                else:
                    for role,bank in (("fit",fit),("dev",dev)):
                        score(seed,width,arm,bank,role)
