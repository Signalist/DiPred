"""Predict a single 20-frame window from measured velocity alone."""
import argparse
from pathlib import Path

import numpy as np
import torch

from flow import Native
from state_data import HERE, UNIT, acquire, unpack
from fit_state import restored

class Forecaster:
    def __init__(self,arm='direct',seed=42):
        self.native=Native()
        self.stats=torch.load(HERE/'weights/normalization.pt',map_location='cuda')
        self.direct=restored('direct_long',42)
        self.branch=None if arm=='direct' else restored(arm,seed)

    @torch.inference_mode()
    def __call__(self,prefix):
        if prefix.ndim!=5 or tuple(prefix.shape[1:])!=(2,20,32,64):
            raise ValueError('Expected measured [N,2,20,32,64] physical velocity.')
        raw,signals,_,calls=acquire(self.native,prefix)
        features=(signals-self.stats['mean'])/self.stats['scale']
        forecast=raw+UNIT*unpack(self.direct(features)[0])
        if self.branch is not None:
            forecast=forecast+UNIT*unpack(self.branch(features)[0])
        return forecast,calls

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--arm',default='direct',choices=['direct','k1','k4','fir','removed','k1_detach','k4_detach','k1_center','fir_center'])
    p.add_argument('--seed',default=42,type=int)
    args=p.parse_args()
    a=np.load(args.input,allow_pickle=False)
    single=a.ndim==4
    x=torch.as_tensor(a[None] if single else a,dtype=torch.float32,device='cuda').contiguous()
    value,calls=Forecaster(args.arm,args.seed)(x)
    assert calls==4*len(x)
    with args.output.open('wb') as out:
        np.save(out,(value[0] if single else value).cpu().numpy(),allow_pickle=False)

