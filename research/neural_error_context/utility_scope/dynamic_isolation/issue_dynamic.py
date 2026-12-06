"""Issue a mean-preserving spatial residual forecast in the original physical field shape."""
import argparse
import numpy as np
import torch

from train import ARMS,HERE,MeanPreserving
from issue_spatial import SpatialIssue
from spatial_cycle import center_net
from issued import Library
from fit_state import device
from train_repair import load_reverse
from issue import Issue


class DynamicIssue(SpatialIssue):
    def __init__(self,arm='signed',seed=42,budget=1200):
        if arm not in ARMS:
            raise ValueError(arm)
        device()
        self.arm=arm
        c=torch.load(HERE/f'{arm}_{seed}_{budget}.pt',map_location='cpu')
        if (c['arm'],c['seed'],c['budget'])!=(arm,seed,budget):
            raise ValueError('wrong checkpoint identity')
        self.n=MeanPreserving(arm).cuda().eval().requires_grad_(False)
        self.n.load_state_dict(c['weights'])
        # A common, fully historical base for each information treatment.
        self.center=center_net('history')
        self.observer=None if arm=='none' else load_reverse('expanded')
        self.library=Library(arm=='history')
        self.native=None if arm=='history' else Issue('strong')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observed')
    p.add_argument('forecast')
    p.add_argument('--arm',default='signed',choices=ARMS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=1200)
    args=p.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    out=DynamicIssue(args.arm,args.seed,args.budget)(x).cpu().numpy()
    np.save(args.forecast,out)
