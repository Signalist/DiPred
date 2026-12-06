"""Use an actual observation as the only external input to a trained support repair."""
import argparse

import numpy as np
import torch
from evidence import HERE,Support,center_net,device
from support_operator import ARMS,MemoryRepair
from issue_spatial import SpatialIssue
from issued import Library
from issue import Issue

class SupportIssue(SpatialIssue):
    def __init__(self,arm='shared',seed=42,budget=900):
        if arm not in ARMS:
            raise ValueError(arm)
        device()
        self.arm=arm
        obj=torch.load(HERE/f'{arm}_{seed}_{budget}.pt',map_location='cpu')
        if (obj['arm'],obj['seed'],obj['budget'])!=(arm,seed,budget):
            raise ValueError('Unexpected support model identity')
        self.n=MemoryRepair(arm).cuda().eval().requires_grad_(False)
        self.n.load_state_dict(obj['weights'])
        self.center=center_net('history')
        self.library=Library(arm=='history')
        self.native=None if arm=='history' else Issue('strong')
        self.support=Support()

    @torch.no_grad()
    def from_fields(self,x,z):
        h=self.center(x,z)
        return self.n(x,z,h,*self.support(x))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('history')
    p.add_argument('forecast')
    p.add_argument('--arm',choices=ARMS,default='shared')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.history,allow_pickle=False),device='cuda',dtype=torch.float32)
    if x.ndim not in (4,5) or x.shape[-4:]!=(2,20,32,64):
        p.error('shape must be [2,20,32,64] or [N,2,20,32,64]')
    prediction=SupportIssue(a.arm,a.seed,a.budget)(x)
    np.save(a.forecast,prediction.cpu().numpy())
