"""One measured window in physical units -> one corrected field, no future accesses."""
import argparse
import numpy as np
import torch
from common import legal
from fit_state import WEIGHTS,restored,device
from state_data import Native,UNIT,acquire,unpack
from fine_point import load_fine

class FineForecast:
    def __init__(self,arm='fine',seed=42,tag=''):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.point=load_fine(arm,seed,tag=tag)
    def context(self,x):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64):
            raise ValueError('physical x must be [batch,2,20,32,64]')
        b,f,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        v=b+UNIT*unpack(self.direct((f-self.stats['mean'])/self.stats['scale'])[0])
        z=legal(x,b,v)
        return b,v,z,f
    @torch.inference_mode()
    def __call__(self,x):
        _,v,z,f=self.context(x)
        return v+self.point(z,f)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--arm',default='fine')
    p.add_argument('--tag',default='')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.input,allow_pickle=False),device='cuda',dtype=torch.float32)
    one=x.ndim==4
    result=FineForecast(a.arm,a.seed,a.tag)(x[None] if one else x).cpu().numpy()
    np.save(a.output,result[0] if one else result)
