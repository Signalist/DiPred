"""Standalone fixed-history predictor with an optional nonlinear native-dependent increment."""
import argparse
import numpy as np
import torch
from fit_null import HERE,REV,NullHead
from issue_reverse import ReverseIssue
from issued import Library
from spatial_cycle import center_net,residual_image,SpatialRepair
from train_repair import load_reverse
from fit_state import device
from issue import Issue

class NestedIssue(ReverseIssue):
    def __init__(self,arm='nested',seed=42):
        device()
        self.arm=arm
        self.n=NullHead(arm).cuda().eval()
        o=torch.load(HERE/f'{arm}_{seed}_1200.pt',map_location='cpu')
        assert o['arm']==arm and o['seed']==seed
        self.n.load_state_dict(o['weights'])
        self.history=SpatialRepair('history').cuda().eval()
        self.history.load_state_dict(torch.load(REV/'spatial_history_42_1200.pt',map_location='cpu')['weights'])
        self.history_base=center_net('history');self.reverse=load_reverse('expanded')
        self.library=Library(arm=='history')
        self.native=None if arm=='history' else Issue('strong')

    @torch.no_grad()
    def from_fields(self,x,z):
        h=self.history(x,z,residual_image(x,z,self.reverse,'history'),self.history_base(x,z))
        return self.n(x,z,h)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('history');p.add_argument('forecast')
    p.add_argument('--arm',choices=['nested','plain','history'],default='nested')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.history,allow_pickle=False),device='cuda',dtype=torch.float32)
    np.save(a.forecast,NestedIssue(a.arm,a.seed)(x).cpu().numpy())
