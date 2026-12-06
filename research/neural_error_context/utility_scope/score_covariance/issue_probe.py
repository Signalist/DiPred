"""Reproduce a frozen direction probe from a 20-frame observation and one native forecast."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from probe_native import HERE, Library, Native, device, restored, WEIGHTS, acquire, unpack, UNIT, center_net, patch, relation, transport

def unpatch(x):
    n=x.shape[0]
    return x.reshape(n,4,8,20,2,8,8).permute(0,4,3,1,5,2,6).reshape(n,2,20,32,64)

class ProbeIssue:
    def __init__(self,arm='stage_relation'):
        device()
        p=json.loads((HERE/'readout.json').read_text())['actions']
        if arm not in p:
            raise ValueError(arm)
        self.arm=arm
        self.coeff=torch.tensor(p[arm],device='cuda').repeat_interleave(5,0)
        self.historical=Library(history=True)
        self.base=center_net('history')
        if arm!='unchanged':
            self.native=Native()
            self.direct=restored('direct_long',42)
            self.norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')

    @torch.no_grad()
    def from_issued(self,x,b=None,v=None,f=None):
        h=self.base(x,self.historical(x))
        if self.arm=='unchanged':
            return h
        d=patch(v-h)
        total=self.coeff[:,0,None]*d
        if self.arm=='physical_relation':
            k=relation(patch(v))[0]
            total=total+self.coeff[:,1,None]*transport(k,d)
        elif self.arm in ('stage_relation','shuffled_relation'):
            ss=[relation(patch(unpack(f[...,32*j:32*(j+1)])))[0] for j in range(4,10)]
            g=torch.stack(ss,-1).mean(-1)
            if self.arm=='shuffled_relation':
                perm=torch.tensor([12,3,17,0,9,15,5,19,6,7,4,13,1,10,2,18,8,14,11,16],device=x.device)
                total=total+self.coeff[:,3,None]*transport(g.index_select(2,perm).index_select(3,perm),d)
            else:
                total=total+self.coeff[:,2,None]*transport(g,d)
        return h+unpatch(total)

    @torch.no_grad()
    def __call__(self,x):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('Expected real past windows [N,2,20,32,64]')
        if self.arm=='unchanged':
            return self.from_issued(x)
        b,f,_,calls=acquire(self.native,x.contiguous())
        if calls!=4*len(x):raise RuntimeError(calls)
        v=b+UNIT*unpack(self.direct((f-self.norm['mean'])/self.norm['scale'])[0])
        return self.from_issued(x,b,v,f)

@torch.no_grad()
def audit():
    from probe_native import stream, digest
    device()
    (x,b,f,y),rows=next(stream('source_selection'))
    x,b,f,y=[u[:1] for u in (x,b,f,y)]
    meta=rows[0]
    old=pd.read_csv(HERE/'action_leads.csv.gz',usecols=['role','file','origin','rate','model','lead','mse'])
    old=old[(old.role.eq('source_selection'))&old.file.eq(meta['file'])&old.origin.eq(meta['origin'])&old.rate.eq(meta['rate'])]
    out=[]
    for arm in ('unchanged','native','physical_relation','stage_relation','shuffled_relation'):
        model=ProbeIssue(arm)
        if arm=='unchanged':
            v=None
        else:
            v=b+UNIT*unpack(model.direct((f-model.norm['mean'])/model.norm['scale'])[0])
        cached=model.from_issued(x,b,v,f)
        t=cached.sub(y).square().mean((1,3,4)).flatten()
        expected=torch.as_tensor(old[old.model.eq(arm)].sort_values('lead').mse.values,device=t.device)
        exact_gap=float((t-expected).abs().max())
        assert exact_gap<2e-8,(arm,exact_gap)
        durations=[]
        for _ in range(4):
            torch.cuda.synchronize()
            ts=time.perf_counter()
            live=model(x)
            torch.cuda.synchronize()
            durations.append((time.perf_counter()-ts)*1000)
        tol=float((cached-live).abs().max())
        assert torch.allclose(cached,live,rtol=3e-3,atol=3e-5)
        out.append(dict(arm=arm,observation_sha=digest(x),absolute_mse_gap=exact_gap,
                        output_cache_gap=tol,median_issue_ms=float(np.median(durations)),
                        denoises=0 if arm=='unchanged' else 4))
    pd.DataFrame(out).to_csv(HERE/'issue_audit.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('history',nargs='?')
    p.add_argument('forecast',nargs='?')
    p.add_argument('--arm',default='stage_relation')
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    if a.audit:audit()
    else:
        x=torch.as_tensor(np.load(a.history,allow_pickle=False),device='cuda',dtype=torch.float32)
        np.save(a.forecast,ProbeIssue(a.arm)(x).cpu().numpy())
