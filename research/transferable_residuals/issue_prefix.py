"""Issue a physical 20-frame velocity from a prefix, one original DiPred trajectory and frozen heads."""
import argparse
import numpy as np
import torch
from issue import Issue
from fit_state import device
from direction_panel import CoordinateForecast
from issue_risk_panel import GlobalForecast
from history_bridge import restore_parts

class PrefixIssue:
    def __init__(self,arm='global',seed=42):
        self.direct=Issue('strong')
        self.arm=arm
        if arm=='history':self.history=restore_parts('learned_risk',seed)
        elif arm=='global':self.model=GlobalForecast(['full'],[seed])
        elif arm in ('ortho','q_only'):self.model=CoordinateForecast([arm],[seed])
        elif arm!='strong':raise ValueError(arm)
        self.seed=seed

    @torch.inference_mode()
    def predict(self,x):
        if x.ndim==4:x=x[None]
        v,z=self.direct._prepare(x)
        if self.arm=='strong':return v
        if self.arm=='history':return self.history(x)
        s=self.model.scale.scale(z)
        if self.arm=='global':
            q=v+self.model.center.location(z,s)
            return self.model.from_reference(x,q)[0][f'full_{self.seed}']
        q=v+self.model.location.location(z,s)
        return self.model.predict(x,q)[f'{self.arm}_{self.seed}']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed',help='Physical float velocities, [2,20,32,64] or [batch,2,20,32,64]')
    p.add_argument('output');p.add_argument('--arm',choices=['global','history','ortho','q_only','strong'],default='global')
    p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    device();x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device='cuda')
    np.save(a.output,PrefixIssue(a.arm,a.seed).predict(x).cpu().numpy())
