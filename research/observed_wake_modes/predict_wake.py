"""Deploy from 20 observed physical frames. The CLI accepts no target arrays."""
import argparse
import numpy as np
import torch
from fit_state import WEIGHTS, device, restored
from state_data import Native, acquire, unpack, UNIT
from modes import ROOT, Readout, basis_from, observations, physical
from driven import Driven, motion_context


class Predictor:
    def __init__(self, arm, seed=42):
        device()
        self.native=Native()
        self.arm=arm
        self.direct=restored('direct_long',42)
        self.simple=restored('simple_fit',42)
        self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        if arm not in ('native','simple','direct'):
            kind=arm if arm in ('history','forecast') else 'pixel'
            packet=torch.load(ROOT/(('native' if kind=='forecast' else kind)+f'_full_{seed}.pt'),map_location='cuda')
            self.scale=packet['scale']
            self.model=Readout().cuda().eval()
            self.model.load_state_dict(packet['model'])
            if arm in ('transport','mix'):
                self.ck=torch.load(ROOT/f'driven_{arm}_{seed}.pt',map_location='cuda')
                self.gate=Driven().cuda().eval()
                self.gate.load_state_dict(self.ck['model'])

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64):
            raise ValueError('Expected [batch,2,20,32,64] in physical units.')
        b,raw,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        if self.arm=='native':
            return b
        f=(raw-self.stats['mean'])/self.stats['scale']
        if self.arm=='simple':
            return b+UNIT*unpack(self.simple(f)[0])
        base=b+UNIT*unpack(self.direct(f)[0])
        if self.arm=='direct':
            return base
        basis=basis_from(x) if self.arm=='history' else basis_from(b) if self.arm=='forecast' else None
        px=observations(x,b,raw,basis,self.native.std)
        d=physical(self.model(px/self.scale),basis)
        if self.arm in ('transport','mix'):
            context=(motion_context(px)-self.ck['mu'])/self.ck['sd']
            d=self.gate(d,context,self.arm)
        return base+d

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--arm',choices=['native','simple','direct','history','forecast','pixel','transport','mix'],required=True)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    x=np.load(args.input,allow_pickle=False)
    single=x.ndim==4
    y=Predictor(args.arm,args.seed)(torch.as_tensor(x[None] if single else x,device='cuda',dtype=torch.float32))
    np.save(args.output,(y[0] if single else y).cpu().numpy())
