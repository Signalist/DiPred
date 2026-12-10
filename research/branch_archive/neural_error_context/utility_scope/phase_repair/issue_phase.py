"""Issue from an existing x,b,v triplet or directly from the physical observation."""
import argparse
from pathlib import Path
import json
import os
import sys
if __name__ == '__main__' and 'DIPRED_PHASE_ENV' not in os.environ:
    script = Path(__file__).resolve()
    os.execvpe('bash', ['bash','-c','source "$1" && shift && exec "$@"','phase',
                       str(script.parent/'env.sh'),sys.executable,str(script),*sys.argv[1:]],
               dict(os.environ,DIPRED_PHASE_ENV='1'))
import torch
import numpy as np
from local_data import HERE, SOURCE, digest, device
from phase_net import PhaseRepair
from time_clock import TimeRepair
from spatial_cycle import center_net
from issued import Library
from state_data import acquire, UNIT, unpack
from issue import Issue


class PhaseIssue:
    def __init__(self, arm='warp', seed=42, steps=900):
        device()
        stem = f'{arm}_{seed}_{steps}'
        path = HERE/(stem+'.pt')
        receipt = json.loads((HERE/(stem+'_receipt.json')).read_text())
        assert receipt['sha'] == digest(path)
        c = torch.load(path, map_location='cpu')
        assert (arm,seed,steps,c['selected']) == (c['arm'],c['seed'],c['steps'],receipt['selected'])
        self.history = arm in ('history','time_history')
        name = 'expanded_hist_affine_42_1200.pt' if self.history else 'expanded_affine_42_1200.pt'
        assert receipt['center_sha'] == digest(SOURCE/name)
        cls = TimeRepair if arm in ('time','time_history') else PhaseRepair
        self.model = cls(arm).cuda().eval().requires_grad_(False)
        self.model.load_state_dict(c['weights'])
        self.center = center_net('history' if self.history else 'signed')
        self.library = Library(self.history)
        self.native = None

    @torch.inference_mode()
    def from_center(self,x,bank,center):
        return self.model(x,bank,center)

    @torch.inference_mode()
    def from_library(self, x, bank):
        return self.model(x,bank,self.center(x,bank))

    @torch.inference_mode()
    def from_fields(self, x, b, v):
        return self.from_library(x,self.library(x,b,v))

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:
            x=x[None]
        if x.shape[1:]!=(2,20,32,64):
            raise ValueError('Expected physical velocities of shape [N,2,20,32,64]')
        if self.history:
            return self.from_fields(x,None,None)
        if self.native is None:
            self.native=Issue('strong')
        b,features,_,calls=acquire(self.native.native,x.contiguous())
        assert calls==4*len(x)
        norm=self.native.norm
        v=b+UNIT*unpack(self.native.direct((features-norm['mean'])/norm['scale'])[0])
        return self.from_fields(x,b,v)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed')
    p.add_argument('output')
    p.add_argument('--arm',choices=['warp','direct','history','time','time_history'],default='warp')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=900)
    cfg=p.parse_args()
    x=torch.as_tensor(np.load(cfg.observed,allow_pickle=False),dtype=torch.float32,device='cuda')
    np.save(cfg.output,PhaseIssue(cfg.arm,cfg.seed,cfg.steps)(x).cpu().numpy())
