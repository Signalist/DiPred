"""A forecast-only API; no family, risk weights, true future or calibration labels at inference."""
import argparse
import json
import os
import sys
from pathlib import Path
if __name__=='__main__' and 'DIPRED_RISK_ENV' not in os.environ:
    path=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','risk',str(path.parent/'env.sh'),
                       sys.executable,str(path),*sys.argv[1:]],dict(os.environ,DIPRED_RISK_ENV='1'))
import numpy as np
import torch
from risk_data import HERE,sha,device
from risk_model import model,field_bank
from history import experts
from issued import Library
from issue import Issue
from state_data import acquire,unpack,UNIT


class RiskIssue:
    def __init__(self,tag='issued_all_full_robust_42_900'):
        device()
        r=json.loads((HERE/(tag+'_receipt.json')).read_text())
        path=HERE/(tag+'.pt')
        assert sha(path)==r['weight_sha']
        ck=torch.load(path,map_location='cpu')
        self.net=model().cuda().eval().requires_grad_(False)
        self.net.load_state_dict(ck['weights'])
        self.route=r['route'];self.history=r['arm'].startswith('hist')
        self.library=Library(self.history) if self.route=='issued' else None
        self.native=None

    @torch.inference_mode()
    def from_fields(self,x,b,v):
        library=self.library(x,b,v) if self.library else None
        h=experts(x) if self.route=='clean' else None
        return self.net(x,field_bank(h,b,v,library,self.route,self.history))

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError('Expected physical [B,2,20,32,64] velocities')
        if self.history:
            return self.from_fields(x,None,None)
        if self.native is None:
            self.native=Issue('strong')
        b,features,_,n=acquire(self.native.native,x.contiguous());assert n==4*len(x)
        norm=self.native.norm
        v=b+UNIT*unpack(self.native.direct((features-norm['mean'])/norm['scale'])[0])
        return self.from_fields(x,b,v)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed');p.add_argument('output');p.add_argument('--tag',default='issued_all_full_robust_42_900')
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device='cuda')
    np.save(a.output,RiskIssue(a.tag)(x).cpu().numpy())
