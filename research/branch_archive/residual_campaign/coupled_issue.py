"""Sample physical forecasts from observed velocities with one native four-evaluation path."""
import argparse
import numpy as np
import torch
from coupled_model import MixedPrior, load_generator
from issue import Issue


class CoupledIssue:
    def __init__(self,arm,seed=42):
        self.backbone=Issue('strong')
        self.prior=MixedPrior()
        self.net=None if arm=='mixed' else load_generator(arm,seed)

    @torch.inference_mode()
    def sample(self,x,members=32,seed=42):
        if members<=0: raise ValueError('members must be positive')
        v,z=self.backbone._prepare(x)
        s=self.prior.law.scale(z)
        e0=self.prior.sample(s,members,torch.Generator(device=x.device).manual_seed(seed))
        return v+(self.net.sample(z,s,e0) if self.net is not None else e0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('observations')
    p.add_argument('output')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--weights-seed',type=int,default=42)
    p.add_argument('--members',type=int,default=32)
    args=p.parse_args()
    x=torch.as_tensor(np.load(args.observations,allow_pickle=False),device='cuda',dtype=torch.float32)
    result=CoupledIssue(args.arm,args.weights_seed).sample(x[None] if x.ndim==4 else x,args.members,args.seed)
    np.save(args.output,result.cpu().numpy())
