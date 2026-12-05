"""Issue physical velocity for endpoint-score and temporal Gaussian controls."""
import argparse
import numpy as np
import torch
from common import legal
from fit_state import WEIGHTS, device, restored
from law import Law
from location import model_from
from objectives import restored as objective
from state_data import Native, UNIT, acquire, unpack
from temporal_control import Temporal
from transport import draw


class FieldIssue:
    def __init__(self,arm,model_seed=42):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.law=Law('separable')
        self.arm=arm
        if arm in ('joint','local'):
            self.net=objective(arm,model_seed)
        elif arm in ('pixel','regions'):
            self.net=model_from(arm,model_seed)
        elif arm in ('pooled','rbf','conditional_time'):
            self.temporal=Temporal()
        else:
            raise ValueError(arm)

    @torch.inference_mode()
    def predict(self,x,members=32,draw_seed=42):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or members<1: raise ValueError('Invalid issue shape or members')
        b,f,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        v=b+UNIT*unpack(self.direct((f-self.norm['mean'])/self.norm['scale'])[0])
        z=legal(x,b,v);s=self.law.scale(z)
        e0=self.law.sample(s,members,torch.Generator(device=x.device).manual_seed(draw_seed))
        if self.arm in ('joint','local'):
            e=draw(self.net,z,s,e0,2)
        elif self.arm in ('pixel','regions'):
            e=self.net(z,s)[None]+e0
        else:
            e=self.temporal.sample(self.arm,z,s,e0)
        return v[None]+e


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['joint','local','pixel','regions','pooled','rbf','conditional_time'])
    p.add_argument('observed');p.add_argument('output')
    p.add_argument('--model-seed',type=int,default=42)
    p.add_argument('--members',type=int,default=32)
    p.add_argument('--draw-seed',type=int,default=42)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    forecast=FieldIssue(a.arm,a.model_seed).predict(x[None] if x.ndim==4 else x,a.members,a.draw_seed)
    np.save(a.output,forecast.cpu().numpy())
