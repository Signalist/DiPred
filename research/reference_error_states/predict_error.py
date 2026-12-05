"""Predict a physical velocity field from the observed twenty frames."""
import argparse
import numpy as np
import torch
from common import ROOT,legal,threshold
from error_model import Residual
from fit_state import WEIGHTS,restored,device
from state_data import Native,UNIT,acquire,unpack

class Forecast:
    def __init__(self,arm='mix_ce',seed=42):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.model=Residual(arm).cuda().eval()
        self.model.load_state_dict(torch.load(ROOT/f'{arm}_{seed}.pt',map_location='cuda')['state'])
        self.tau=threshold()

    @torch.inference_mode()
    def issue(self,x,baseline=False):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64):
            raise ValueError('Expected physical velocities [N,2,20,32,64]')
        b,features,_,n=acquire(self.native,x.contiguous())
        assert n==4*len(x)
        v=b+UNIT*unpack(self.direct((features-self.stats['mean'])/self.stats['scale'])[0])
        if baseline:return v
        d,_,_=self.model(legal(x,b,v),self.tau)
        return v+d

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--arm',choices=['direct','wide','mt','mix_zero','mix_ce','mix_cond'],default='mix_ce')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    x=torch.tensor(np.load(a.input,allow_pickle=False),dtype=torch.float32,device='cuda')
    out=Forecast(a.arm,a.seed).issue(x[None] if x.ndim==4 else x).cpu().numpy()
    np.save(a.output,out[0] if x.ndim==4 else out)
