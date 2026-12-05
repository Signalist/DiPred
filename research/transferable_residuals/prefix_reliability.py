"""Learn how much of an issued path to trust from pre-issue temporal evidence."""
import argparse
import csv
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from common import load
from fit_state import device,probability
from path_training import data,restore,Law
from dynamics import raw

ROOT=Path(__file__).resolve().parent


def pool(x):
    return F.avg_pool2d(F.pad(x,(3,3,3,3),mode='replicate'),7,1)


def basis(x,q):
    m=x.mean(2,keepdim=True)
    history=x-m;scale=(pool(history.square().mean(2))+history.square().mean((2,3,4))[:,:,None,None]*.05+1e-10).sqrt()[:,:,None]
    return m,scale,history/scale,(q-m)/scale


class Reliability(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.h=nn.Sequential(nn.Conv2d(44,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,40,3,padding=1),nn.SiLU())
        self.hout=nn.Conv2d(40,40,1);nn.init.zeros_(self.hout.weight);nn.init.zeros_(self.hout.bias)
        self.ref=nn.Sequential(nn.Conv2d(86,40,1),nn.SiLU(),nn.Conv2d(40,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,40,1))
        nn.init.zeros_(self.ref[-1].weight);nn.init.zeros_(self.ref[-1].bias)

    def forward(self,x,q):
        m,s,h,r=basis(x,q)
        ctx=self.h(torch.cat((torch.asinh(m[:,:,0]/.1),torch.log(s[:,:,0]/.02),torch.asinh(h).flatten(1,2)),1))
        hp=self.hout(ctx).reshape_as(x)
        if self.arm=='history':return m+s*hp
        energy=pool(r.square().mean(2)).clamp_min(1e-12).log()/2
        start=pool((r[:,:,0]-h[:,:,-1]).square()).clamp_min(1e-12).log()/2
        dist=pool(r.diff(dim=2).square().mean(2)).clamp_min(1e-12).log()/2
        o=self.ref(torch.cat((ctx,torch.asinh(r).flatten(1,2),energy,start,dist),1)).reshape_as(x)
        if self.arm=='free':return m+s*(hp+o)
        return m+s*torch.lerp(hp,r,o.sigmoid())


def shift(x,q,mode,rng):
    if mode=='nominal':return q
    m=x.mean(2,keepdim=True);n=len(x)
    if mode=='held':return m+1.6*(q-m)+.5*(x[:,:,-1:]-m)
    # Independent of targets: shift the gain and persistent signed displacement over physically observed structure.
    def noise(shape):return torch.randn(shape,device=x.device,generator=rng)
    g=noise((n,2,1,1,1)).clamp(-2,2)
    k=noise((n,2,1,1,1)).clamp(-2,2)
    ramp=torch.linspace(0,1,20,device=x.device)[None,None,:,None,None]
    amp=(1.0*g+.5*ramp*k).clamp(-3,3).exp()
    offset=noise((n,2,1,1,1))*(.2*m + x[:,:,-1:]-m)
    altered=m+(q-m)*amp+offset
    nominal=torch.rand((n,1,1,1,1),device=x.device,generator=rng)<.5
    return torch.where(nominal,q,altered)


def batch(role):
    prior=Law('separable');net=restore('biv',42,2250)
    z,x,v,w,e,rows=data(role,net,prior)
    return x,v+w,v+e,rows


@torch.no_grad()
def validate(net,valid):
    x,q,y,rows=valid;vals=[]
    for mode in ['nominal','held']:
        v=torch.cat([net(a,shift(a,b,mode,None)) for a,b in zip(x.split(6),q.split(6))])
        mse=(v-y).square().flatten(1).mean(1);base=(y-q).square().flatten(1).mean(1)
        tab=pd.DataFrame(rows).assign(m=mse.cpu().numpy(),b=base.cpu().numpy()).groupby(['re','file'])[['m','b']].mean().groupby('re').mean()
        vals.append(float((tab.m/tab.b).mean()))
    return vals


def train(seed,arms,steps):
    device();tr=batch('fit');va=batch('source_selection');x,q,y,rows=tr
    ids=np.random.default_rng(seed).choice(len(x),(steps,8),p=probability(rows))
    for arm in arms:
        torch.manual_seed(seed);m=Reliability(arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00075,weight_decay=.0001)
        best=float('inf');rng=torch.Generator(device='cuda').manual_seed(seed+129)
        with (ROOT/f'prefix_{arm}_{seed}.csv').open('w') as f:
            log=csv.writer(f);log.writerow(['step','loss','grad','source_nominal_ratio','source_shift_ratio'])
            for k in range(steps+1):
                v=[None,None]
                if k%150==0 or k==steps:
                    v=validate(m,va);score=np.mean(v)
                    if score<best:
                        best=score;torch.save(dict(weights=m.state_dict(),seed=seed,step=k,score=v),ROOT/f'prefix_{arm}_{seed}.pt')
                if k==steps:log.writerow([k,None,None,*v]);break
                ix=ids[k];h=x[ix];ref=shift(h,q[ix],'nominal' if arm in ('plain','history') else 'train',rng)
                m0,s,_,_=basis(h,ref);pred=m(h,ref);loss=((pred-y[ix])/s.clamp_min(.0003)).square().mean()
                opt.param_groups[0]['lr']=.00075 if k<2100 else .0002
                opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
                log.writerow([k,float(loss),float(grad),*v])
                if v[0] is not None:f.flush()
        print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['learned','plain','free','history']);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=3300)
    a=p.parse_args();train(a.seed,a.arms,a.steps)
