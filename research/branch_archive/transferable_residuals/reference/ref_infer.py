"""One raw physical prefix and one optional externally supplied physical reference."""
import argparse
import numpy as np
import torch
from fit_state import WEIGHTS,device,restored
from state_data import Native,UNIT,acquire,unpack
from ref_model import load_reference

class ReferenceForecast:
    def __init__(self,arm,seed=42,tag='',native_reference='direct'):
        self.arm=load_reference(arm,seed,tag=tag)
        self.reference=native_reference
        self.native=Native()
        if self.reference=='direct':
            self.strong=restored('direct_long',42)
            self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
    @torch.inference_mode()
    def __call__(self,x):
        b,f,_,calls=acquire(self.native,x)
        assert calls==4*len(x)
        q=b if self.reference=='native' else b+UNIT*unpack(self.strong((f-self.stats['mean'])/self.stats['scale'])[0])
        return self.arm(x,q)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input');ap.add_argument('output')
    ap.add_argument('--reference-npy')
    ap.add_argument('--reference',choices=('direct','native'),default='direct')
    ap.add_argument('--arm',required=True);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--tag',default='')
    a=ap.parse_args();device()
    x=torch.as_tensor(np.load(a.input,allow_pickle=False),device='cuda',dtype=torch.float32)
    single=x.ndim==4;x=x[None] if single else x
    with torch.inference_mode():
        if a.reference_npy:
            q=torch.as_tensor(np.load(a.reference_npy,allow_pickle=False),device='cuda',dtype=torch.float32)
            pred=load_reference(a.arm,a.seed,tag=a.tag)(x,q[None] if q.ndim==4 else q)
        else:pred=ReferenceForecast(a.arm,a.seed,a.tag,a.reference)(x)
    np.save(a.output,pred[0].cpu().numpy() if single else pred.cpu().numpy())
