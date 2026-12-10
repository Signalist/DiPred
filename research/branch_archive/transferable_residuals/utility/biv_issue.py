"""Independent physical observation entry for BIV-centred defect corrections."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from biv_anchored import BIVAnchored
from biv_defect import BIVReadout
from issue_basis import ROOT
from issue import Issue
from law import Law
from fit_state import device,load_split
from common import load


class BIVIssue:
    def __init__(self,arm='evolution',seed=42,anchored=True):
        self.strong=Issue('strong')
        self.scale=Law('separable')
        self.head=BIVAnchored(arm,seed) if anchored else BIVReadout(arm,seed)

    @torch.inference_mode()
    def __call__(self,x):
        v,z=self.strong._prepare(x)
        return v+self.head(z,self.scale.scale(z))


@torch.inference_mode()
def verify():
    device()
    raw=load_split('source_selection');d=load('source_selection')
    assert raw['rows']==d['rows']
    x=raw['x'][:1].cuda();z=d['z'][:1].cuda();v=d['base'][:1].cuda()
    issue=BIVIssue();s=issue.scale.scale(z)
    arms={'anchored':issue.head,'linear':BIVAnchored('linear'), 'kinematic':BIVAnchored('kinematic'),
          'original BIV':BIVAnchored('biv'),'six':BIVReadout('evolution')}
    diff={}
    def prepare(k):
        base,zz=issue.strong._prepare(x)
        return base+arms[k](zz,issue.scale.scale(zz))
    for k,fn in arms.items():
        pred=prepare(k);expect=v+fn(z,s)
        delta=(pred-expect).abs().max().item()
        assert delta<1e-4
        diff[k]=delta
    (ROOT/'utility_biv_issue_checks.json').write_text(json.dumps(diff,indent=2))
    rng=np.random.default_rng(512);rows=[];labels=list(arms)
    for rep in range(-3,30):
        for j in rng.permutation(len(labels)):
            k=labels[j];torch.cuda.synchronize();start=time.perf_counter();arr=prepare(k);torch.cuda.synchronize()
            if rep>=0:rows.append(dict(rep=rep,arm=k,ms=(time.perf_counter()-start)*1000))
    r=pd.DataFrame(rows);r.to_csv(ROOT/'utility_biv_timing_raw.csv',index=False)
    r.groupby('arm').ms.agg(median='median',p10=lambda x:x.quantile(.1),p90=lambda x:x.quantile(.9)).to_csv(ROOT/'utility_biv_timing.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--observed');p.add_argument('--output')
    p.add_argument('--arm',default='evolution');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--six',action='store_true');a=p.parse_args()
    if a.verify:verify()
    else:
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
        result=BIVIssue(a.arm,a.seed,not a.six)(x[None] if x.ndim==4 else x)
        np.save(a.output,result.cpu().numpy())
