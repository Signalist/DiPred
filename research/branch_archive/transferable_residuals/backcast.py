"""Reverse-time velocities furnish measurable test-time reference discrepancy."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import probability,device
from prefix_reliability import batch,basis,shift
from external_data import ROOT


def blocks(x):
    return torch.stack([x[:,:,-1],x[:,:,-5:].mean(2),x[:,:,-12:-6].mean(2)],2)


class Reverse(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(42,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,6,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,q):
        loc=q[:,:,:1]
        # Absolute physical location and all temporal differences are available to the reverse model.
        x=torch.cat((loc[:,:,0]/.1,torch.asinh((q-loc)/.01).flatten(1,2)),1)
        return loc+.01*self.net(x).reshape(len(q),2,3,32,64)


def reverse(seed,steps):
    tr=batch('fit');va=batch('source_selection')
    torch.manual_seed(seed);net=Reverse().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008)
    rng=np.random.default_rng(seed);idx=rng.choice(len(tr[0]),(steps,8),p=probability(tr[-1]))
    valweight=torch.tensor(probability(va[-1]),dtype=torch.float32,device='cuda')
    best=float('inf');out=[]
    for i in range(steps+1):
        v=None
        if i%150==0 or i==steps:
            with torch.no_grad():
                score=torch.cat([(net(f)-blocks(h)).square().flatten(1).mean(1) for f,h in zip(va[2].split(6),va[0].split(6))])
                v=float(valweight@score)
            if v<best:
                best=v;torch.save(dict(weights=net.state_dict(),step=i,mse=v),ROOT/f'reverse_{seed}.pt')
        if i==steps:out.append(dict(step=i,validation=v));break
        ix=idx[i];x,y=tr[0][ix],tr[2][ix];_,s,_,_=basis(x,y)
        loss=((net(y)-blocks(x))/s.clamp_min(.0004)).square().mean();opt.zero_grad(set_to_none=True);loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();out.append(dict(step=i,loss=float(loss),gradient=float(g),validation=v))
    pd.DataFrame(out).to_csv(ROOT/f'reverse_{seed}.csv',index=False);print('reverse',seed,best,flush=True)


def moment(x):
    # Each vector coordinate is aggregated over a local 7x7 area.
    return F.avg_pool2d(F.pad(x,(3,3,3,3),mode='replicate'),7,1)


class Resolve(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.reverse=Reverse().cuda().eval().requires_grad_(False)
        self.reverse.load_state_dict(torch.load(ROOT/'reverse_42.pt')['weights'])
        self.net=nn.Sequential(nn.Conv2d(66,40,1),nn.SiLU(),nn.Conv2d(40,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,60,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,q):
        m,s,h,r=basis(x,q);last=x[:,:,-1:];candidates=[q,m.expand_as(q),last.expand_as(q)]
        obs=blocks(x)
        basic=[h[:,:,k] for k in [0,5,10,15,19]]+[r[:,:,k] for k in [0,4,9,14,19]]
        basic=torch.asinh(torch.cat(basic,1))
        residual=[]
        for p in candidates:
            if self.arm=='learned':past=self.reverse(p)
            else:past=p[:,:,:1]
            delta=((past-obs)/s).flatten(1,2)
            residual.append(delta)
        features=[moment(d) for d in residual]+[moment(d.square()) for d in residual]
        for i,j in [(0,1),(0,2),(1,2)]:features.append(moment(residual[i]*residual[j]).mean(1,keepdim=True))
        # Boundary controls get the same local feature tensor and number of trainable parameters.
        known=torch.asinh(torch.cat(features,1))
        if self.arm=='without':known=torch.zeros_like(known)
        ratio=moment(r.square().mean(2)).clamp_min(1e-12).log()
        pace=moment(h.diff(dim=2).square().mean(2)).clamp_min(1e-12).log()
        spread=s[:,:,0].clamp_min(1e-8).log()
        feat=torch.cat((basic,known,ratio,pace,spread,torch.asinh(m[:,:1,0]/.1)),1)
        weights=self.net(feat).reshape(len(x),3,1,20,32,64).softmax(1)
        return sum(weights[:,i]*p for i,p in enumerate(candidates))


def screen(seed,arms,steps):
    tr=batch('fit');va=batch('source_selection');x,q,y,rows=tr
    idx=np.random.default_rng(seed).choice(len(x),(steps,8),p=probability(rows))
    for arm in arms:
        torch.manual_seed(seed);net=Resolve(arm).cuda();opt=torch.optim.AdamW(net.net.parameters(),lr=.0008)
        gen=torch.Generator(device='cuda').manual_seed(seed+359);best=float('inf');out=[]
        for i in range(steps+1):
            val=None
            if i%150==0 or i==steps:
                from prefix_reliability import validate
                val=validate(net,va)
                if np.mean(val)<best:
                    best=np.mean(val);torch.save(dict(weights=net.net.state_dict(),score=val,step=i),ROOT/f'backcast_{arm}_{seed}.pt')
            if i==steps:out.append(dict(step=i,val=val));break
            ix=idx[i];xx=x[ix];qq=shift(xx,q[ix],'train',gen)
            _,s,_,_=basis(xx,qq);pred=net(xx,qq)
            loss=((pred-y[ix])/s.clamp_min(.0004)).square().mean()
            opt.param_groups[0]['lr']=.0008 if i<1600 else .0002
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.net.parameters(),2.);opt.step()
            out.append(dict(step=i,loss=float(loss),grad=float(g),nominal=None if val is None else val[0],stress=None if val is None else val[1]))
        pd.DataFrame(out).to_csv(ROOT/f'backcast_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['reverse','screen']);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=2400);p.add_argument('--arms',nargs='+',default=['learned','boundary','without'])
    a=p.parse_args();device()
    if a.phase=='reverse':reverse(a.seed,a.steps)
    else:screen(a.seed,a.arms,a.steps)
