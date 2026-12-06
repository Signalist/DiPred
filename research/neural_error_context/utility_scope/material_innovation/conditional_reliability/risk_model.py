"""Fit a small decision readout with a fixed, exact physical quadratic."""

import hashlib

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from features import CHUNKS, MODES

SEEDS=(42,7,109)
FOLDS=4
UPDATES=240


def risk(a,w):
    prior,hh,mm,hm,eh,em=a.unbind(-1)
    h,m=w.unbind(-1)
    return prior+hh*h.square()+mm*m.square()+2*hm*h*m-2*(eh*h+em*m)


def simplex_optimal(a):
    """Analytic enumeration of the unconstrained optimum and all three edges."""
    prior,hh,mm,hm,eh,em=a.unbind(-1)
    zero=torch.zeros_like(hh)
    h=(eh/hh.clamp_min(1e-16)).clamp(0,1)
    m=(em/mm.clamp_min(1e-16)).clamp(0,1)
    edge=((em-eh+hh-hm)/(hh+mm-2*hm).clamp_min(1e-16)).clamp(0,1)
    determinant=hh*mm-hm.square()
    safe=determinant>hh*mm*1e-9
    integral=determinant.where(safe,torch.ones_like(determinant))
    interior=torch.stack(((mm*eh-hm*em)/integral,(hh*em-hm*eh)/integral),dim=-1)
    allowed=safe & (interior>=0).all(-1) & (interior.sum(-1)<=1)
    alternatives=torch.stack((torch.stack((h,zero),-1),torch.stack((zero,m),-1),
                              torch.stack((1-edge,edge),-1),interior),dim=-2)
    loss=risk(a.unsqueeze(-2),alternatives)
    loss[...,3]=loss[...,3].masked_fill(~allowed,float("inf"))
    best=loss.argmin(-1)
    win=alternatives.gather(-2,best[...,None,None].expand(*best.shape,1,2)).squeeze(-2)
    assert (win>=0).all() and (win.sum(-1)<=1+1e-10).all()
    return win


def blocks(a):
    return torch.stack([p.mean(1) for p in a.split(CHUNKS,dim=1)],dim=1)


def schedule(table):
    roster=table[["domain","file"]].drop_duplicates()
    pieces=[]
    for domain,part in roster.groupby("domain",sort=True):
        part=part.copy()
        part["order"]=part.file.map(lambda s:hashlib.sha256(("material-risk-v1/"+domain+"/"+s).encode()).hexdigest())
        part=part.sort_values("order")
        part["fold"]=np.arange(len(part))%FOLDS
        pieces.append(part.drop(columns="order"))
    joint=pd.concat(pieces,ignore_index=True)
    mapping={(r.domain,r.file):int(r.fold) for r in joint.itertuples()}
    folds=np.asarray([mapping[(a,b)] for a,b in zip(table.domain,table.file)])
    for label in range(FOLDS):
        fitted=set(zip(table.domain.iloc[folds!=label],table.file.iloc[folds!=label]))
        test=set(zip(table.domain.iloc[folds==label],table.file.iloc[folds==label]))
        assert fitted and test and fitted.isdisjoint(test)
    return folds,joint


def case_weights(stats,table):
    # Equal domain and original-file mass, unit of risk fixed by the training originals.
    n=table.groupby(["domain","file"]).file.transform("size").to_numpy()
    scale=table.assign(baseline=stats[...,0].mean(1).cpu().numpy()).groupby(
        ["domain","file"]).baseline.mean().groupby(level=0).mean().clip(lower=2e-8)
    ng=table.groupby("domain").file.nunique()
    weight=1/(n*table.domain.map(ng).to_numpy()*table.domain.map(scale).to_numpy())
    return torch.as_tensor(weight/weight.mean(),device=stats.device,dtype=torch.float32),scale.to_dict()


class Head(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.first=nn.Linear(count,20)
        self.last=nn.Linear(40,3)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self,field,history_only=False):
        x=F.silu(self.first(field))
        all_time=x.mean(dim=1,keepdim=True).expand_as(x)
        logit=self.last(torch.cat((x,all_time),dim=-1))
        if history_only:
            logit=torch.cat((logit[...,:2],torch.full_like(logit[...,2:],float("-inf"))),dim=-1)
        return logit.softmax(-1)


def fit(f,stats,weights,mode,seed,updates=UPDATES):
    torch.manual_seed(seed)
    mean=f.mean((0,1),keepdim=True)
    inv=f.std((0,1),keepdim=True).clamp_min(.02).reciprocal()
    x=((f-mean)*inv).clamp(-6,6)
    model=Head(f.shape[-1]).to(f.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    physical=stats.float()
    lengths=stats.new_tensor(CHUNKS).float()/20
    diag=[]
    for loc in range(updates):
        prob=model(x,mode=="only_history")
        adjusted=risk(physical,prob[...,1:])-physical[...,0]
        loss=(adjusted*lengths*weights[:,None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g=float(model.first.weight.grad.norm())
        opt.step()
        if loc in (0,1,59,119,239,updates-1):
            diag.append((loc+1,float(loss.detach()),g,float(prob[...,2].detach().mean())))
    assert np.isfinite(diag).all() and diag[1][2]>0
    check=dict(shift=mean.cpu(),inverse=inv.cpu(),weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
               features=f.shape[-1],parameters=sum(p.numel() for p in model.parameters()),trace=diag)
    return check


@torch.inference_mode()
def predict(checkpoint, f, mode):
    model=Head(checkpoint["features"]).to(f.device).eval()
    model.load_state_dict(checkpoint["weights"])
    features=((f-checkpoint["shift"].to(f.device))*checkpoint["inverse"].to(f.device)).clamp(-6,6)
    return model(features,mode=="only_history")[...,1:]
