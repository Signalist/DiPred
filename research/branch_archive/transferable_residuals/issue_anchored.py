"""Issue one corrected 20×2 velocity forecast from the 20 observed fields alone."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from fit_state import device
from issue import Issue
from law import Law

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'utility'))
from biv_anchored import BIVAnchored


class AnchoredIssue:
    def __init__(self,seed=42):
        self.direct=Issue('strong')
        self.scale=Law('separable')
        self.head=BIVAnchored('evolution',seed)

    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        if tuple(x.shape[1:])!=(2,20,32,64):raise ValueError('Expected [N,2,20,32,64] physical velocities')
        v,z=self.direct._prepare(x)
        return v+self.head(z,self.scale.scale(z))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('output');p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    a=p.parse_args();device();inputs=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    prediction=AnchoredIssue(a.seed).predict(inputs);np.save(a.output,prediction.cpu().numpy())
