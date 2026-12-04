"""All forecasts start with exactly 20 observations, step in blocks of 20 and share the frozen TS backbone."""
import json
import os
from pathlib import Path
import torch
from torch import nn
from research.residual_mechanism.common import base_model,configure,write_json,ROOT
from research.residual_mechanism.long200.data import get,LONG
from research.residual_mechanism.long200.trajectory import load_trajectory
from research.residual_mechanism.long200.roll import load_head
from research.simpleres_regression.model import delta
from research.simpleres_regression.corr import load_net
from research.structured_residual.core import Native
from research.residual_20to20.data import digest

HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('DIPRED_INNOVATION_RESULTS',HERE/'results')).expanduser().resolve()
CFG=json.loads((HERE/'protocol.json').read_text())
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=CFG['seeds']


def center(x):
    return x-x.mean(2,keepdim=True)


class Readout(nn.Module):
    def __init__(self,kind,extra_channels=0):
        super().__init__()
        self.kind=kind
        self.trunk=nn.Sequential(nn.Conv2d(163+extra_channels,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(32,40,1))
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)

    def forward(self,h0,h,b,f,m,age,mu,sd,extra=None):
        inputs=[((x-mu)/sd).flatten(1,2) for x in (h0,h,b)]
        inputs.extend([((f-b)/.02).flatten(1,2),m[:,:,0]/.02,age.view(-1,1,1,1).expand(-1,1,*h.shape[-2:])])
        if extra is not None: inputs.append((extra/.02).flatten(1,2))
        v=.02*self.trunk(torch.cat(inputs,1)).reshape_as(f)
        if self.kind=='split': return center(v)
        if self.kind=='mean': return v.mean(2,keepdim=True).expand_as(v)
        return v


class Engine:
    def __init__(self,seed):
        self.seed=seed
        self.native=Native()
        self.spec=base_model(seed)
        self.spec[0].eval().requires_grad_(False)
        self.mean=load_trajectory('trajectory_direct',seed).eval().requires_grad_(False)
        self.detach=load_trajectory('trajectory_direct_detach',seed).eval().requires_grad_(False)
        self.old=load_head('direct',seed,'common')[0]
        self.corr=load_net('nnfree',20,42) if seed==42 else None

    def local(self,h):
        m,k,mu,sd=self.spec
        b=self.native(h.contiguous())
        return b,b+delta(m,k,h,b,mu,sd)

    def step(self,h0,h,j,method,net=None):
        b,f=self.local(h)
        age=h.new_full((len(h),),min(j/9,1.))
        mu,sd=self.spec[2:]
        m=self.mean(h0,h,b,f,age,mu,sd)[0]
        if method=='native': p=b
        elif method=='simple': p=f
        elif method=='mean318': p=f+m
        elif method=='corr_refit': p=b+net(h0,h,b,20*j)
        elif method=='detach318': p=f+self.detach(h0,h,b,f,age,mu,sd)[0]
        elif method=='archived_direct': p=f+self.old(h0,h,b,f,age,mu,sd)[0]
        elif method.startswith('strong_'):
            prior=self.old(h0,h,b,f,age,mu,sd)[0]
            p=f+prior+net(h0,h,b,f,m,age,mu,sd,prior)
        elif method in ('corr','corr_mean','corr_dynamic'):
            corr=b+self.corr(h0,h,b,20*j)
            if method=='corr': p=corr
            elif method=='corr_mean': p=f+(corr-f).mean(2,keepdim=True)
            else: p=f+m+center(corr-f)
        else: p=f+m+net(h0,h,b,f,m,age,mu,sd)
        return b,f,m,p

    @torch.no_grad()
    def issue(self,h0,blocks,method,net=None):
        if h0.shape[1:]!=(2,20,32,64) or blocks<1: raise ValueError('Expected [N,2,20,32,64] and positive block count')
        h=h0
        for j in range(blocks):
            b,f,m,p=self.step(h0,h,j,method,net)
            yield h,b,f,m,p
            h=p

def load_net_fit(kind,seed,last=False):
    name=f"{kind}-{seed}{'-last' if last else ''}.pt"
    lockpath=next(OUT/x for x in ('study-lock.json','final-lock.json','lock.json') if (OUT/x).exists())
    lock=json.loads(lockpath.read_text())
    assert digest(OUT/name)==lock['weights'][name]
    from neural import Head
    if kind.startswith('strong_'): net=Readout(kind.split('_')[1],40)
    elif kind=='corr_refit': net=Head('nnfree',20)
    else: net=Readout(kind.split('_')[0])
    net=net.cuda().eval()
    net.load_state_dict(torch.load(OUT/name,map_location='cuda')['model'])
    return net
