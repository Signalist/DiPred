"""Inference and exploratory file-level evaluation of a frozen-center residual."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_fixed import HERE,Increment,ROOT,physical,representation
from score_panel import SevenBank
from issue_matched import MatchedAffineIssue
from physical_metrics import rows as physical_rows
from fit_state import device
from issue import Issue
from state_data import UNIT, acquire, unpack

class FixedHead:
    def __init__(self,mode='signed',seed=42):
        self.mode=mode;self.inc=Increment(mode).cuda().eval()
        self.inc.load_state_dict(torch.load(HERE/f'{mode}_{seed}_1200.pt',map_location='cuda')['weights'])
    @torch.inference_mode()
    def from_features(self,base,f,p):
        return base+physical((self.inc(f)[...,None]*p[...,7:,:]).sum(-2))

class FixedIssue:
    def __init__(self,mode='signed',seed=42):
        self.native=Issue('strong');self.bank=SevenBank();self.center=MatchedAffineIssue(1200)
        self.head=FixedHead(mode,seed)
    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim==4:x=x[None]
        b,features,_,calls=acquire(self.native.native,x.contiguous())
        assert calls==4*len(x)
        normalized=(features-self.native.norm['mean'])/self.native.norm['scale']
        v=b+UNIT*unpack(self.native.direct(normalized)[0])
        bank=self.bank(x,b,v);c=self.center.from_fields(x,bank)
        f,p,_=representation(x,bank,'raw_action' if self.head.mode=='raw' else 'full')
        return self.head.from_features(c,f,p)

class FixedSuite:
    def __init__(self):
        self.center=MatchedAffineIssue(1200)
        self.heads={(m,s):FixedHead(m,s) for m in ('signed','raw','power') for s in (42,7,109)}
    @torch.inference_mode()
    def __call__(self,x,bank):
        base=self.center.from_fields(x,bank)
        out={'matched_affine_1200':base}
        for mode in ('full','raw_action'):
            f,p,_=representation(x,bank,mode)
            for (m,s),head in self.heads.items():
                if (m=='raw')==(mode=='raw_action'):
                    out[f'fixed_{m}_{s}']=head.from_features(base,f,p)
        return out

@torch.inference_mode()
def score(role,it):
    device();suite=FixedSuite();recs=[]
    for x,bank,y,rows in it:
        x,bank,y=[v.cuda() for v in (x,bank,y)]
        preds=suite(x,bank)
        for name,z in preds.items():
            recs.extend(physical_rows(rows,name,z,y,preds['matched_affine_1200']))
    d=pd.DataFrame(recs);d.to_csv(HERE/(role+'_leads.csv.gz'),index=False)
    cols=['mse','dynamic','lag1','lag4','dot','energy','mean_field']
    d.groupby(['domain','file','arm'])[cols].mean().groupby(['domain','arm']).mean().to_csv(HERE/(role+'_registered.csv'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--score',nargs='+');p.add_argument('--input');p.add_argument('--output');a=p.parse_args()
    if a.score:
        from action_audit import inputs
        for role in a.score:score(role,inputs(role))
    else:
        if not a.input or not a.output:p.error('pass --input history.npy and --output forecast.npy')
        device();x=torch.as_tensor(np.load(a.input,allow_pickle=False),dtype=torch.float32,device='cuda')
        np.save(a.output,FixedIssue()(x).cpu().numpy())
