"""Issue physical point forecasts from legal observations. All extra fields come from the same path."""
import argparse
import json
import numpy as np
import torch
from issue_basis import ROOT,Directions
from budget_issue import Issue
from dynamics import defects,restore_evolution
from global_utility import apply
from utility_net import restore
from defect_net import load_defect_net


class UtilityReadout:
    """At the component interface z encodes X,b,v. Returns physical d to add to v."""
    def __init__(self,arm='evolution',mode='wide',seed=42):
        if mode not in ('direct','wide'):raise ValueError(mode)
        self.arm,self.mode=arm,mode
        self.evolution=restore_evolution(seed) if arm in ('evolution','kinematic','original_directions') or arm.startswith(('def','kin')) else None
        self.net=None
        if arm in ('evolution','kinematic','original_directions'):
            b=json.loads((ROOT/f'utility_coefficients_{seed}.json').read_text())[mode][arm]
            self.beta=torch.tensor(b,device='cuda')
        elif arm.startswith(('def','kin')):
            if mode!='wide':raise ValueError('Neural gates trained with wide proposal only')
            self.net=load_defect_net(arm,seed)
        elif arm in ('utility','mixmse','direct'):
            if mode!='wide':raise ValueError('Neural gates trained with wide proposal only')
            self.net=restore(arm,seed)
        elif arm not in ('strong','wide'):raise ValueError(arm)

    @torch.inference_mode()
    def __call__(self,z,w=None,s=None):
        if self.mode=='direct':
            w=torch.zeros_like(z[:,42:82].reshape(-1,2,20,32,64))
        if self.arm=='strong':return torch.zeros_like(w)
        if self.arm=='wide':return w
        if self.evolution is None:return self.net(z,w,s)[0]
        de,kin=defects(self.evolution,z,w)
        d=kin if self.arm.startswith('kin') else de
        if self.net is not None:return self.net(z,w,s,d)[0]
        return apply(z,w,torch.zeros_like(d) if self.arm=='original_directions' else d,self.beta)


class UtilityIssue:
    def __init__(self,arm='evolution',mode='wide',seed=42):
        self.direct=Issue('strong')
        self.proposer=Directions() if mode=='wide' else None
        self.head=UtilityReadout(arm,mode,seed)

    @torch.inference_mode()
    def __call__(self,x):
        v,z=self.direct._prepare(x)
        w,s=self.proposer(z) if self.proposer is not None else (None,None)
        return v+self.head(z,w,s)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('observed');p.add_argument('output');p.add_argument('--arm',default='evolution')
    p.add_argument('--mode',default='wide',choices=['wide','direct']);p.add_argument('--seed',default=42,type=int);a=p.parse_args()
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    y=UtilityIssue(a.arm,a.mode,a.seed)(x[None] if x.ndim==4 else x)
    np.save(a.output,y.cpu().numpy())
