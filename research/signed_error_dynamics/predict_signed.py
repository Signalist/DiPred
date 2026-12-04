"""One forecast of twenty physical velocity frames from twenty observations."""
import argparse
import numpy as np
import torch
from fit_state import WEIGHTS,device,restored
from state_data import Native,UNIT,acquire,unpack
from modes import observations
from signed_model import features,load_net

class Forecast:
    def __init__(self,arm='moving_phase',seed=42):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.arm=arm
        self.net,self.scale=load_net(arm,seed)

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64):
            raise ValueError('Expected physical velocities [batch,2,20,32,64]')
        b,signals,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        v=b+UNIT*unpack(self.direct((signals-self.stats['mean'])/self.stats['scale'])[0])
        px=observations(x,b,signals,None,self.native.std)
        z=features(px,b,v,self.arm)
        return v+self.net(z/self.scale)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed')
    p.add_argument('output')
    p.add_argument('--arm',choices=['moving_phase','fixed_phase','envelope','phase_fir','phase_driven','phase_init','joint'],default='moving_phase')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    a=np.load(args.observed,allow_pickle=False)
    x=torch.as_tensor(a,device='cuda',dtype=torch.float32)
    pred=Forecast(args.arm,args.seed)(x[None] if x.ndim==4 else x)
    np.save(args.output,(pred[0] if x.ndim==4 else pred).cpu().numpy())
