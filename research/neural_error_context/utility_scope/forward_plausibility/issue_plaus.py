"""One frozen native issue, plus a backward pass only through the source-trained critic, if needed."""
import argparse
import json
import os
import sys
from pathlib import Path
if __name__=='__main__' and 'DIPRED_PLAUS_CLI' not in os.environ:
    p=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','plaus',str(p.parent/'env.sh'),sys.executable,str(p),*sys.argv[1:]],dict(os.environ,DIPRED_PLAUS_CLI='1'))
import numpy as np
import torch
from action import ARMS,arrangement,lift
from plaus_data import HERE,device
from fit_direction import restore
from calibrate import load_cal
from issued import Library
from spatial_cycle import center_net
from issue import Issue
from state_data import acquire,unpack,UNIT


class PlausibilityIssue:
    @torch.inference_mode(False)
    def __init__(self,arm='mixed'):
        device();self.arm=arm
        needs=['mixed'] if arm in ('mixed','mixed_precondition','confidence','temporal_confidence') else ['local'] if arm in ('local','local_precondition') else [arm] if arm in ('raw','direct') else ['direct'] if arm=='direct_plain' else []
        self.models={k:restore(k) for k in needs}
        self.coefficient=None if arm=='direct_plain' else load_cal(arm)
        self.center=center_net('signed');self.library=Library();self.native=None

    @torch.no_grad()
    def from_center(self,x,bank,c):
        # An outer evaluator may enable inference_mode. Only the candidate path needs a VJP.
        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False):
                return self.from_center(x.clone(),bank.clone(),c.clone())
        if self.arm=='direct_plain':
            return self.models['direct'](x,bank,c)
        f,u=arrangement(x,bank,c,self.models,[self.arm])[self.arm]
        return c+lift(self.coefficient(f))*u

    @torch.no_grad()
    def from_fields(self,x,b,v):
        bank=self.library(x,b,v);return self.from_center(x,bank,self.center(x,bank))

    @torch.no_grad()
    def __call__(self,x):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('physical [N,2,20,32,64] velocities required')
        if self.native is None:self.native=Issue('strong')
        b,features,_,count=acquire(self.native.native,x.contiguous());assert count==4*len(x)
        norm=self.native.norm;v=b+UNIT*unpack(self.native.direct((features-norm['mean'])/norm['scale'])[0])
        return self.from_fields(x,b,v)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('x');ap.add_argument('out')
    ap.add_argument('--arm',choices=[*ARMS,'direct_plain'],default='mixed');a=ap.parse_args()
    x=torch.as_tensor(np.load(a.x,allow_pickle=False),device='cuda',dtype=torch.float32)
    np.save(a.out,PlausibilityIssue(a.arm)(x).cpu().numpy())
