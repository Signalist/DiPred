"""Estimate the preceding mid-field error after the current native draw and propagate it into the issued field."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import ROOT
from .full_residual_smoother_data import SEEDS, filename
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


VIEWS = ("history","current","shuffled","decoder","direct","joint")
MIDDLE = slice(11,21)
MODES = 8
OFFSETS = [(dy,dx) for dy in (-1,0,1) for dx in (-6,-3,0,3,6)]


def coeff(v,t):
    return torch.einsum("kt,bctyx->bckyx", cosine_basis(t,v.device)[1:MODES+1].to(v.dtype),v-v.mean(2,keepdim=True))


def middle(v):
    out=torch.zeros_like(v)
    out[...,MIDDLE]=v[...,MIDDLE]
    return out


class Bank:
    def __init__(self):
        parts=[torch.load(filename(s),map_location="cpu") for s in SEEDS]
        assert len({p["code"] for p in parts})==len({p["backbone"] for p in parts})==1
        self.code=parts[0]["code"]
        self.backbone=parts[0]["backbone"]
        self.rows=pd.DataFrame([r for p in parts for r in p["rows"]])
        for k in ("issued","raw","features","mse","truth"):
            setattr(self,k,torch.cat([p[k] for p in parts]).cuda())
        held=sorted(self.rows.condition.unique())[2::3]
        self.fit=self.rows[~self.rows.condition.isin(held)&(self.rows.origin_seed!=971)]
        self.held=self.rows[self.rows.condition.isin(held)]
        self.new=self.rows[~self.rows.condition.isin(held)&(self.rows.origin_seed==971)]
        assert not set(self.fit.file)&set(self.held.file)

    def cues(self,idx,j):
        return (self.issued[idx,0],self.issued[idx,j],self.raw[idx,j],self.raw[idx,j+1],self.features[idx,j],j)

    def labels(self,idx,j):
        h=self.issued[idx,j]
        p=self.issued[idx,j+1]
        parent=middle(coeff((self.truth[idx,j]-h)[:,:,10:],10))
        child=coeff(self.truth[idx,j+1]-p,20)
        return parent,child


def local_design(q):
    b,c,k,h,w=q.shape
    z=F.pad(q.flatten(1,2),(6,6,1,1))
    return torch.cat([z[:,:,1+dy:1+dy+h,6+dx:6+dx+w] for dy,dx in OFFSETS],1)


class Propagator:
    def __init__(self,bank):
        freq=bank.fit.groupby("condition").file.transform("size")
        weights=(1/freq).to_dict()
        stats={}
        for step in range(1,10):
            stage=min(step,3)
            for chunk in np.array_split(bank.fit.index,24):
                idx=torch.as_tensor(chunk.values,device="cuda")
                j=torch.full_like(idx,step)
                q,y=bank.labels(idx,j)
                z=torch.cat((local_design(q),y.flatten(1,2)),1).flatten(2).double()
                weight=torch.tensor([weights[i] for i in chunk],device="cuda")
                s=((z@z.transpose(1,2))*weight[:,None,None]).sum(0)
                if stage in stats:
                    stats[stage].add_(s)
                else:
                    stats[stage]=s
        self.filters={}
        for stage,s in stats.items():
            n=len(OFFSETS)*2*MODES
            for kind in ("space","point"):
                ids=torch.arange(n,device="cuda")
                if kind=="point":
                    at=OFFSETS.index((0,0))*2*MODES
                    ids=ids[at:at+2*MODES]
                xx=s[ids][:,ids]
                d=xx.diagonal()
                w=torch.linalg.solve(xx+(.04*d+.0001*d.mean()+1e-18).diag(),s[ids,n:])
                weight=s.new_zeros(2*MODES,2*MODES,3,13)
                for oi,(dy,dx) in enumerate(OFFSETS):
                    if kind=="space":
                        weight[:,:,1+dy,6+dx]=w.T[:,oi*2*MODES:(oi+1)*2*MODES]
                    elif (dy,dx)==(0,0):
                        weight[:,:,1,6]=w.T
                self.filters[kind,stage]=weight.float()
        atomic_save({k:v.cpu() for k,v in self.filters.items()},ROOT/"weights/full_residual_smoother_operator.pt")

    def apply(self,q,j,kind="space"):
        out=torch.zeros_like(q)
        for stage in (1,2,3):
            chosen=j.clamp_max(3)==stage
            if chosen.any():
                out[chosen]=F.conv2d(q[chosen].flatten(1,2),self.filters[kind,stage],padding=(1,6)).unflatten(1,(2,MODES))
        return out


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        width=48
        self.first=nn.Conv2d(4*40+48+8,width,1)
        self.layers=nn.ModuleList([nn.Sequential(nn.GroupNorm(6,width),nn.SiLU(),
                                  nn.Conv2d(width,width,3,padding=d,dilation=d)) for d in (1,2,4,1)])
        self.head=nn.Conv2d(width,2*MODES,1)
        nn.init.normal_(self.head.weight,std=.002)
        nn.init.zeros_(self.head.bias)

    def forward(self,cues,view,perm=None):
        x,h,prior,current,latent,j=cues
        mean=x.mean(2,keepdim=True)
        unit=(x-mean).square().mean((1,2,3,4),keepdim=True).clamp_min(.004**2).sqrt()
        speed=x.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        if view=="history":
            current=prior
        if view=="shuffled":
            current=current.gather(2,perm[:,None,:,None,None].expand_as(current))
        normalized=[((v-mean)/unit).flatten(1,2) for v in (x,h,prior,current)]
        if view=="decoder":
            extra=latent/latent.square().mean((1,2,3),keepdim=True).clamp_min(1e-8).sqrt()
        else:
            # Same occupied input width. These summaries are deterministic functions of the visible carrier.
            a=((current-mean)/unit)
            extra=torch.cat((normalized[-1],a.mean(2),a.std(2,unbiased=False),a.amin(2),a.amax(2)),1)
        one=torch.ones_like(h[:,0,:1])
        yy=torch.linspace(-1,1,h.size(-2),device=h.device)[None,None,:,None]
        xx=torch.linspace(-1,1,h.size(-1),device=h.device)[None,None,None,:]
        age=j[:,None,None,None].float()
        meta=torch.cat((mean[:,:,0]/speed[:,:,0],one*(unit[:,:,0]/.02).log(),one*(speed[:,:,0]/.2).log(),
                        one*age/(age+3),one*(age==1),one*yy,one*xx),1)
        z=self.first(torch.cat([*normalized,extra,meta],1))
        for block in self.layers:
            z=z+block(z)
        out=self.head(z).unflatten(1,(2,MODES))*unit
        return out if view=="direct" else middle(out)


def mse_units(x):
    return (x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(.004**2)


def pairs(table):
    return [(i,j) for i in table.index for j in range(1,10)]


@torch.inference_mode()
def score(bank,prop,net,view,items,role,seed,include_oracles=False):
    out=[]
    for start in range(0,len(items),48):
        ids,ages=np.asarray(items[start:start+48]).T
        idx,j=[torch.as_tensor(a,device="cuda") for a in (ids,ages)]
        cues=bank.cues(idx,j)
        q,y=bank.labels(idx,j)
        # Each held example receives a fixed permutation independent of its target.
        perm=np.stack([np.random.default_rng(741+int(i)*13+int(a)).permutation(20) for i,a in zip(ids,ages)])
        pred=net(cues,view,torch.as_tensor(perm,device="cuda"))
        actions={view:(pred,None) if view=="direct" else (prop.apply(pred,j),pred)}
        neg=-middle(coeff(cues[1][:,:,10:],10))
        if include_oracles:
            actions.update(measured_space=(prop.apply(q,j),q),measured_point=(prop.apply(q,j,"point"),q),
                           issued_wave=(prop.apply(neg,j),neg))
        p=coeff(bank.issued[idx,j+1],20)
        b=coeff(cues[3],20)
        base=prop.apply(neg,j)
        for name,(delta,state) in actions.items():
            for level in ("child","parent") if state is not None else ("child",):
                if level=="child":
                    fields=[p,b,base,delta,y]
                    denom=bank.mse[idx,j]
                    length=20
                else:
                    fields=[neg,state,q]
                    denom=q.double().square().sum(2).mean((1,2,3))/10
                    length=10
                z=torch.stack(fields,1).flatten(2).double()
                gram=z@z.transpose(1,2)/(2*length*16*32)
                for i,a,err,m in zip(ids,ages,denom.tolist(),gram.cpu().numpy()):
                    r=bank.rows.iloc[i].to_dict()
                    row=dict(**r,role=role,window=a+1,stage=min(int(a),3),arm=name,level=level,seed=seed,
                             mse=err,gain=2*m[-2,-1]-m[-2,-2])
                    for u in range(len(m)):
                        for v in range(u,len(m)):
                            row[f"g{u}{v}"]=m[u,v]
                    out.append(row)
    return pd.DataFrame(out)


def train(bank,prop,view,seed,steps):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    net=Network().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    config=dict(seed=seed,view=view,steps=steps,batch=24,source_cache_sha=bank.code,code_sha=sha(Path(__file__)),
                backbone_sha=bank.backbone,train_files=sorted(set(bank.fit.file)),held_files=sorted(set(bank.held.file)))
    tag=f"full_residual_smoother_{view}_{seed}"
    resume=ROOT/"weights"/(tag+"_resume.pt")
    curve=[]
    first=0
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state_all(ck["cuda"])
        first,curve=ck["step"],ck["curve"]
    prob=1/bank.fit.groupby("condition").file.transform("size").values
    prob/=prob.sum()
    tic=perf_counter()
    for k in range(first+1,steps+1):
        ids=rng.choice(bank.fit.index,config["batch"],p=prob)
        idx=torch.as_tensor(ids,device="cuda")
        j=torch.as_tensor(rng.integers(1,10,len(idx)),device="cuda")
        perm=torch.as_tensor(rng.random((len(idx),20)).argsort(1),device="cuda")
        cues=bank.cues(idx,j)
        target,child=bank.labels(idx,j)
        pred=net(cues,view,perm)
        units=mse_units(cues[0])
        if view=="direct":
            per=(pred-child).square().mean((1,2,3,4))/units
        else:
            per=(pred-target)[...,MIDDLE].square().mean((1,2,3,4))/units
            if view=="joint":
                child_pred=prop.apply(pred,j)
                per=per+2*(child_pred-child).square().mean((1,2,3,4))/units
        loss=per.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        g=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3))
        if not np.isfinite(g):
            raise FloatingPointError((seed,view,k))
        optimizer.step()
        schedule.step()
        curve.append((k,float(loss.detach()),g))
        if k%200==0 or k==steps:
            atomic_save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),step=k,
                             config=config,curve=curve,numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),
                             cuda=torch.cuda.get_rng_state_all()),resume)
    atomic_save(dict(config=config,model=net.state_dict(),parameters=sum(p.numel() for p in net.parameters()),
                     training_seconds_this_run=perf_counter()-tic),ROOT/"weights"/(tag+".pt"))
    pd.DataFrame(curve,columns=["step","loss","grad"]).to_csv(ROOT/"results"/(tag+"_curve.csv"),index=False)
    records=[]
    for role,table in (("fit",bank.fit[bank.fit.origin_seed==42]),("new_start",bank.new),("held",bank.held)):
        records.append(score(bank,prop,net,view,pairs(table),role,seed,include_oracles=view=="current"))
    d=pd.concat(records,ignore_index=True)
    d.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
    part=d.query('role=="held" and level=="child"').groupby(["arm","condition","file"])[["gain","mse"]].mean()
    eq=part.groupby(["arm","condition"]).mean().groupby("arm").mean()
    print(view,seed,"held unit gain",(100*eq.gain/eq.mse).round(3).to_dict(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    parser.add_argument("--views",nargs="+",choices=VIEWS,default=list(VIEWS))
    parser.add_argument("--steps",type=int,default=800)
    args=parser.parse_args()
    configure("cuda")
    bank=Bank()
    op=Propagator(bank)
    for seed in args.seeds:
        for view in args.views:
            train(bank,op,view,seed,args.steps)
