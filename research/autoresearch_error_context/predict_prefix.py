"""Deploy a frozen P model from one physical observed prefix, with an optional independent learned risk law."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from registry import ROOT,read,sha,CACHE
from release import Endpoints
from models.routing import design,apply

class Predictor:
    def __init__(self,arm):
        self.arm=arm
        lock=read(ROOT/'candidate_lock.json')
        self.model=None
        if arm in lock['models']:
            spec=lock['models'][arm]
            if sha(ROOT/spec['path'])!=spec['sha256']:raise ValueError('coefficient identity')
            self.model=torch.load(ROOT/spec['path'],map_location='cpu')
        elif arm!='affine':raise ValueError(arm)
        if arm=='history_only':
            from scope_issue import HistoryBank
            from core import FixedHistory
            self.bank=HistoryBank();self.hist=FixedHistory()
        else:self.engine=Endpoints()
    def historic(self,x):
        z=self.bank(x)
        return self.hist.from_bank(x,z),z[:,:,2]
    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not torch.isfinite(x).all():
            raise ValueError('Expected finite physical [B,2,20,32,64]')
        if self.arm=='history_only':
            from release import pad
            h,r=self.historic(x)
            errors=[]
            for cut in (10,14):
                pair=self.historic(pad(x[:,:,:cut]))
                errors.append(torch.stack([x[:,:,cut:cut+6]-p[:,:,:6] for p in pair],2))
            support=torch.stack(errors,2)
            base,a=design(x,h,r,support,self.arm)
            return apply(base,a,self.model)
        b,v=self.engine.bv(x)
        if self.arm=='affine':
            return self.engine.aff.from_fields(x,self.engine.bank(x,b,v))
        p=self.engine.full(x,b,v)
        if self.arm in ('activity','affine_mask'):
            # Masked models drop both measured features. Skip the two native calls.
            support=x.new_zeros((len(x),2,2,2,6,1,1))
        else:
            support=self.engine.support(x)
        base,a=design(x,p['history'],p['ridge'],support,self.arm)
        if self.arm.startswith('affine_'):base=p['affine']
        return apply(base,a,self.model)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input');parser.add_argument('output')
    parser.add_argument('--arm',default=None)
    args=parser.parse_args()
    lock=read(ROOT/'candidate_lock.json')
    arr=np.load(args.input,allow_pickle=False)
    x=torch.as_tensor(arr,dtype=torch.float32,device='cuda')
    if x.ndim==4:x=x[None]
    np.save(args.output,Predictor(args.arm or lock['deployment'])(x).cpu().numpy())
