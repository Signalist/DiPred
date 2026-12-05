"""Frozen 20→20 forecasts from physical observed velocity only."""
import argparse
import numpy as np
import torch
from common import legal
from fit_state import device,restored,WEIGHTS
from law import Law
from state_data import Native,acquire,unpack,UNIT
from transport import load_flow,draw
from signed_point import load_point

POINT=('strong','plain','contrast')
DISTRIBUTIONS=('white','correlated','independent','separable','joint')

class Issue:
    def __init__(self,arm):
        device()
        if arm not in POINT+DISTRIBUTIONS:raise ValueError(arm)
        self.arm=arm
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        if arm in ('contrast','plain'):self.regressor=load_point(arm)
        if arm in DISTRIBUTIONS:
            self.law=Law({'white':'independent','correlated':'separable'}.get(arm,arm))
            if arm in ('white','correlated'):self.net=load_flow(arm)

    def _prepare(self,x):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64):raise ValueError('Input must be [N,2,20,32,64]')
        b,feat,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        direct=self.direct((feat-self.norm['mean'])/self.norm['scale'])[0]
        v=b+UNIT*unpack(direct)
        return v,legal(x,b,v)

    @torch.inference_mode()
    def sample(self,x,members=32,seed=42):
        if self.arm not in DISTRIBUTIONS or members<1:raise ValueError('Sampling requires a distribution arm and positive member count')
        v,z=self._prepare(x)
        s=self.law.scale(z)
        rng=torch.Generator(device=x.device).manual_seed(seed)
        e0=self.law.sample(s,members,rng)
        residual=draw(self.net,z,s,e0,4) if self.arm in ('white','correlated') else e0
        return v+residual

    @torch.inference_mode()
    def predict(self,x):
        if self.arm in ('white','correlated'):return self.sample(x,32,42).mean(0)
        v,z=self._prepare(x)
        if self.arm in ('plain','contrast'):return v+self.regressor(z)
        return v

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['predict','sample'])
    p.add_argument('arm',choices=POINT+DISTRIBUTIONS)
    p.add_argument('observed')
    p.add_argument('output')
    p.add_argument('--members',type=int,default=32)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    x=x[None] if x.ndim==4 else x
    model=Issue(a.arm)
    val=model.predict(x) if a.mode=='predict' else model.sample(x,a.members,a.seed)
    np.save(a.output,val.cpu().numpy())
