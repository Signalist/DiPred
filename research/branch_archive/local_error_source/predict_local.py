"""Single legal DiPred call with the chosen frozen local residual assay."""
import argparse
import numpy as np
import torch
from state_data import Native,acquire,unpack,UNIT
from fit_state import WEIGHTS,restored,device
from modes import observations
from source_model import ROOT,Source,inputs,coefficients,speeds,transported

class LocalForecast:
    def __init__(self,seed=42,arm='local'):
        device()
        self.native=Native()
        self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.direct=restored('direct_long',42)
        ck=torch.load(ROOT/f'{arm}_-1_{seed}.pt',map_location='cuda')
        self.source=Source(arm).cuda().eval()
        self.source.load_state_dict(ck['model'])
        self.scale=ck['scale']
        self.weights=coefficients()
        self.added_weights=coefficients(target='after_source')

    @torch.inference_mode()
    def __call__(self,x,action):
        if tuple(x.shape[1:])!=(2,20,32,64):
            raise ValueError('Expected [batch,2,20,32,64].')
        b,raw,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        base=b+UNIT*unpack(self.direct((raw-self.stats['mean'])/self.stats['scale'])[0])
        px=observations(x,b,raw,None,self.native.std)
        s=self.source(inputs(px)/self.scale)
        if action=='current':
            return base+s
        speed=speeds(px)
        if action=='carried':
            return base+transported(s,speed,self.weights)
        if action=='combined':
            return base+s+transported(s,speed,self.added_weights)
        raise ValueError(action)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed');p.add_argument('output')
    p.add_argument('--action',choices=['current','carried','combined'],required=True)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    x=np.load(args.observed,allow_pickle=False)
    single=x.ndim==4
    value=LocalForecast(args.seed)(torch.as_tensor(x[None] if single else x,device='cuda',dtype=torch.float32),args.action)
    np.save(args.output,(value[0] if single else value).cpu().numpy())
