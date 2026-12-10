"""Issue a physical velocity prediction with one frozen four-evaluation DiPred trajectory."""
import os
import sys
from pathlib import Path

if __name__=='__main__' and os.environ.get('DIPRED_MEAN_CLI_READY')!='1':
    # Use the versioned DiPred runtime even when called from a clean shell.
    entry=Path(__file__).resolve()
    setup=entry.parents[2]/'residual_campaign'/'setup.sh'
    environment=dict(os.environ,DIPRED_MEAN_CLI_READY='1')
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"',
                        'dipred-mean',str(setup),sys.executable,str(entry),*sys.argv[1:]],environment)

import argparse
import numpy as np
from mean_model import restore,torch
from issue import Issue
from law import Law

class DirectIssue(Issue):
    def __init__(self,arm,seed,checkpoint):
        super().__init__('strong')
        self.loc=restore(arm,seed,checkpoint)
        self.conditional=not (arm.endswith('_noscale') or arm.startswith('cf_'))
        self.scale=Law('separable') if self.conditional else None
    @torch.inference_mode()
    def predict(self,x):
        v,z=self._prepare(x)
        s=self.scale.scale(z) if self.conditional else torch.ones_like(v)
        return v+self.loc.location(z,s)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed',help='Physical [N,2,20,32,64] or [2,20,32,64] .npy')
    p.add_argument('output',help='One corrected physical velocity field per observation, .npy')
    p.add_argument('--arm',default='standard')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--step',type=int,default=2250)
    args=p.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    if x.ndim==4:x=x[None]
    pred=DirectIssue(args.arm,args.seed,args.step).predict(x)
    np.save(args.output,pred.cpu().numpy())
