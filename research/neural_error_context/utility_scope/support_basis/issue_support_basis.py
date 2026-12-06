"""Standalone local coefficient probe from twenty measured velocity frames."""
import argparse
import numpy as np
import torch

from basis_data import HERE,ARMS,Support,device,untile,center_net,building
from fit_basis import Coefficients
from issue_spatial import SpatialIssue
from issued import Library
from issue import Issue

class BasisIssue(SpatialIssue):
    def __init__(self,arm='signed',seed=42,budget=900,live=True):
        if arm not in ARMS:
            raise ValueError(arm)
        device()
        ck=torch.load(HERE/f'{arm}_{seed}_{budget}.pt',map_location='cpu')
        if (ck['arm'],ck['seed'],ck['budget'])!=(arm,seed,budget):
            raise ValueError('Incorrect basis checkpoint')
        self.arm=arm
        self.net=Coefficients().cuda().eval().requires_grad_(False)
        self.net.load_state_dict(ck['model'])
        self.mu=ck['mu'].cuda()
        self.std=ck['std'].cuda()
        if live:
            self.aux=Support()
            self.center=center_net('signed')
            self.history=center_net('history')
            self.library=Library()
            self.native=Issue('strong')

    @torch.no_grad()
    def from_moments(self,base,direction,features):
        a=self.net(((features-self.mu)/self.std).clamp(-8,8))
        return base+untile((direction*a[...,None,:]).sum(-1))

    @torch.no_grad()
    def from_fields(self,x,fields):
        pure=self.history(x,fields)
        center,directions,cues=building(x,fields,pure,self.aux,self.center)
        return self.from_moments(center,directions[self.arm],cues[self.arm])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('history')
    p.add_argument('forecast')
    p.add_argument('--arm',choices=ARMS,default='signed')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.history,allow_pickle=False),device='cuda',dtype=torch.float32)
    np.save(a.forecast,BasisIssue(a.arm,a.seed,a.budget)(x).cpu().numpy())
