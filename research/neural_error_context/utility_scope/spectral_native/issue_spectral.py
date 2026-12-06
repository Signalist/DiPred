"""Issue the supervised frequency correction from one 20-frame observation."""
import argparse
import numpy as np
import torch

from train import HERE, SpectralResidual
from issue_spatial import SpatialIssue
from spatial_cycle import center_net
from issued import Library
from fit_state import device
from issue import Issue

class SpectralIssue(SpatialIssue):
    def __init__(self,arm='phase',seed=42,budget=900):
        if arm not in SpectralResidual.ARMS:
            raise ValueError(arm)
        device()
        self.arm=arm
        obj=torch.load(HERE/f'{arm}_{seed}_{budget}.pt',map_location='cpu')
        if (obj['arm'],obj['seed'],obj['steps'])!=(arm,seed,budget):
            raise ValueError('wrong model identity')
        self.n=SpectralResidual(arm).cuda().eval().requires_grad_(False)
        self.n.load_state_dict(obj['weights'])
        self.center=center_net('history')
        self.library=Library(arm=='history')
        self.native=None if arm=='history' else Issue('strong')

    @torch.no_grad()
    def from_fields(self,x,fields):
        h=self.center(x,fields)
        return self.n(x,fields,h)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observed')
    p.add_argument('forecast')
    p.add_argument('--arm',choices=SpectralResidual.ARMS,default='phase')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    p=SpectralIssue(a.arm,a.seed,a.budget)(x).cpu().numpy()
    np.save(a.forecast,p)
