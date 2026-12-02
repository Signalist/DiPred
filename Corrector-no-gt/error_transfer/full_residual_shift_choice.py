"""Can legal spatial matches choose the direction that reduces measured velocity error?"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .data import Episodes,ROOT,groups
from .full_residual import Forecast
from wake_audit.evaluate import configure


def tile(v):
    # One scalar per consecutive five-frame block and spatial 8x8 region.
    return v.reshape(len(v),v.size(1),4,5,4,8,8,8).mean((1,3,5,7))


def fluct(v):
    a=v.reshape(len(v),2,4,5,32,64)
    return (a-a.mean(3,keepdim=True)).reshape_as(v)


def shifts(v):
    q=F.pad(v.flatten(1,2),(1,1,1,1),mode="replicate").reshape(len(v),2,20,34,66)
    return [v,q[:,:,:,1:-1,2:],q[:,:,:,1:-1,:-2],q[:,:,:,2:,1:-1],q[:,:,:,:-2,1:-1]]


def features(options,x,h,b,t):
    p=options[0]
    scale=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(.005**2)
    den=scale[:,None,None,None]
    # All comparison fields are already available before observing the target.
    vals=[]
    for reference in (b,p,h,x):
        ac=fluct(reference)
        distances=torch.stack([tile((v-reference).square()) for v in options],-1)/den[...,None]
        directions=torch.stack([tile((fluct(v)-ac).square()) for v in options],-1)/den[...,None]
        vals.extend((distances[...,:1].log1p(),(distances[...,1:]-distances[...,:1]).clamp(-12,12),
                     directions[...,:1].log1p(),(directions[...,1:]-directions[...,:1]).clamp(-12,12)))
    a=torch.cat(vals,-1)
    y=torch.linspace(-1,1,4,device=p.device)[None,None,:,None]
    xgrid=torch.linspace(-1,1,8,device=p.device)[None,None,None,:]
    lead=torch.linspace(-1,1,4,device=p.device)[None,:,None,None]
    unit=torch.ones_like(den).expand(len(p),4,4,8)
    meta=torch.stack((unit*y,unit*xgrid,unit*lead,unit*(t/(80+t)),unit*den.log()),-1)
    return a,meta,scale


@torch.inference_mode()
def collect(seed):
    ds=Episodes("dipred","fit")
    rows=ds.cases(200,"fit",seed)
    model=Forecast(32,"temporal","direct",42,"decoder")
    collection=[]
    for batch in groups(rows,5):
        seq=ds.load(batch,200)
        x=seq[:,:,:20].contiguous()
        def observe(t,h,b,p):
            if not t:return
            opts=shifts(p)
            a,meta,unit=features(opts,x,h,b,t)
            y=seq[:,:,20+t:40+t]  # Measured labels read only after this field has been issued.
            actual=torch.stack([tile((v-y).square()) for v in opts],-1)
            neutral=torch.stack([tile(((opts[i]+opts[i+1])*.5-y).square()) for i in (1,3)],-1)
            for i,r in enumerate(batch):
                collection.append((r,t,a[i].cpu(),meta[i].cpu(),float(unit[i]),actual[i].cpu(),neutral[i].cpu()))
        model(x,200,observe=observe)
    return collection


def arrays(data,mode):
    a=torch.stack([v[2] for v in data]).cuda()
    meta=torch.stack([v[3] for v in data]).cuda()
    if mode=="current":
        # A same-size present-only design repeats the two current-field match families.
        a=torch.cat((a[...,:20],a[...,:20]),-1)
    z=torch.cat((a,meta),-1).flatten(0,-2)
    loss=torch.stack([v[5] for v in data]).cuda()
    scale=loss.new_tensor([v[4] for v in data])[:,None,None,None,None]
    benefit=((loss[...,:1]-loss[...,1:])/scale).reshape(-1,4)
    return z,benefit


def train(data,mode,seed):
    x,y=arrays(data,mode)
    mu=x.mean(0)
    std=x.std(0).clamp_min(.03)
    x=((x-mu)/std).clamp(-8,8)
    counts=pd.Series([v[0]["re"] for v in data]).value_counts()
    mass=x.new_tensor([1/counts[v[0]["re"]] for v in data]).repeat_interleave(128)
    g=torch.Generator(device="cuda").manual_seed(seed)
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.size(-1),48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,4)).cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    for _ in range(380):
        idx=torch.multinomial(mass,768,replacement=True,generator=g)
        loss=(net(x[idx])-y[idx]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step()
    return net,mu,std


@torch.inference_mode()
def measure(data,mode,net,mu,std):
    x,_=arrays(data,mode)
    gain=net(((x-mu)/std).clamp(-8,8)).reshape(len(data),128,4)
    gains=torch.cat((torch.zeros_like(gain[...,:1]),gain),-1)
    physical=torch.stack([v[5] for v in data]).cuda().reshape(len(data),128,5)
    symmetry=torch.stack([v[6] for v in data]).cuda().reshape(len(data),128,2)
    opposite=torch.tensor([0,2,1,4,3],device=x.device)
    out=[]
    for policy in ("selected","always_move","oracle"):
        if policy=="oracle":chosen=physical.argmin(-1)
        elif policy=="always_move":chosen=gain.argmax(-1)+1
        else:chosen=gains.argmax(-1)
        yp=physical.gather(-1,chosen[...,None])[...,0]
        rev=physical.gather(-1,opposite[chosen][...,None])[...,0]
        blurred=symmetry.gather(-1,((chosen-1).clamp_min(0)//2)[...,None])[...,0]
        base=physical[...,0]
        blurred=torch.where(chosen==0,base,blurred)
        values=torch.stack((base.mean(1),yp.mean(1),blurred.mean(1),rev.mean(1),(chosen>0).float().mean(1),
                            (yp<rev).float().sum(1)/(chosen>0).float().sum(1).clamp_min(1)),1).cpu().tolist()
        for (r,t,*_),v in zip(data,values):
            out.append(dict(file=r["file"],condition=r["re"],origin=r["start"],t=t,mode=mode,policy=policy,
                            **dict(zip(("mse","selected_mse","symmetric_mse","reverse_mse","active","direction_hit"),v))))
    return out


def screen(seed):
    data=collect(seed)
    held=set(sorted({v[0]["re"] for v in data})[1::3])
    trainset=[v for v in data if v[0]["re"] not in held]
    reserved=[v for v in data if v[0]["re"] in held]
    out=[]
    ck={}
    for mode in ("current","history"):
        net,mu,std=train(trainset,mode,seed)
        out.extend(measure(reserved,mode,net,mu,std))
        ck[mode]=dict(net=net.cpu().state_dict(),mu=mu.cpu(),std=std.cpu())
    torch.save(dict(seed=seed,models=ck,fit=sorted({v[0]["file"] for v in trainset}),
                    held=sorted({v[0]["file"] for v in reserved})),ROOT/"weights"/f"full_shift_choice_s{seed}.pt")
    d=pd.DataFrame(out)
    d.to_csv(ROOT/"results"/f"full_shift_choice_source_s{seed}.csv.gz",index=False)
    g=d.groupby(["mode","policy","condition","file"])[["mse","selected_mse","symmetric_mse","active","direction_hit"]].mean().groupby(["mode","policy","condition"]).mean().groupby(["mode","policy"]).mean()
    g["gain_pct"]=100*(g.mse-g.selected_mse)/g.mse
    g["vs_symmetric_pct"]=100*(g.symmetric_mse-g.selected_mse)/g.mse
    print(g[["gain_pct","vs_symmetric_pct","active","direction_hit"]].round(5).to_string(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=42)
    a=ap.parse_args()
    configure("cuda")
    screen(a.seed)
