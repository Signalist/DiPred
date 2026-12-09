"""Source-only linear partial-information test for a measured prefix and own action."""
import math
import numpy as np
import pandas as pd
import torch
from .core import Endpoints,ROOT,OUT,cases,reference_tape
from research.predictive_coupling.model import pixels

def design(x,h,r,b,s,extra):
    tt=torch.arange(20)[None,:]+.5;kk=torch.arange(1,5)[:,None]
    dct=(math.sqrt(.1)*torch.cos(math.pi*kk*tt/20))
    def basis(v):
        return torch.einsum('pct,kt->pck',pixels(v).reshape(-1,2,20),dct).flatten(1)
    c=torch.cat([basis(v) for v in (h,b,s)],1)
    if extra=='action': c=torch.cat([c,basis(r)],1)
    elif extra=='prefix': c=torch.cat([c,basis(x)],1)
    return c.double()

def samples(seq,pair,j,arm):
    for i in range(0,len(seq),4):
        x=seq[i:i+4,:,:20]
        b,s=pair[i:i+4,j].unbind(1)
        if j:
            pb,h=pair[i:i+4,j-1].unbind(1);r=h-pb
        else:
            h=x;r=torch.zeros_like(x)
        obs=design(x,h,r,b,s,arm)
        target=seq[i:i+4,:,20*j+20:20*j+40]-s
        yield i,obs,pixels(target-target.mean(2,keepdim=True)).double()

def main():
    torch.set_num_threads(2)
    ep=Endpoints()
    tr,_=cases('fit');va,rows=cases('selection')
    cache=ROOT/'.cache/closed-loop-training'
    sources=[]
    for role,seq in [('fit',tr),('selection',va)]:
        if role=='fit':
            path=cache/('corr-4764-'+'_'.join(map(str,range(len(tr))))+'.pt')
        else:path=cache/'probe-selection-corr.pt'
        if not path.exists():torch.save(reference_tape(ep,seq,'corr'),path)
        sources.append(torch.load(path,map_location='cpu'))
    rec=[]
    for j in range(9):
        for arm in ('context','action','prefix'):
            xx=xy=0
            for _,c,t in samples(tr,sources[0],j,arm):
                xx=xx+c.T@c;xy=xy+c.T@t
            ridge=.02*xx.diagonal().clamp_min(1e-9)
            w=torch.linalg.solve(xx+torch.diag(ridge),xy)
            for i,c,t in samples(va,sources[1],j,arm):
                pred=c@w
                vals=torch.stack([t.square(),(t-pred).square()],-1).reshape(-1,2048,40,2).mean((1,2))
                for row,v in zip(rows[i:i+len(vals)],vals):
                    rec.append([row['file'],row['start'],j+1,arm,float(v[0]),float(v[1])])
    pd.DataFrame(rec,columns=['file','start','block','arm','reference_dynamic','dynamic']).to_csv(OUT/'prefix-probe.csv',index=False)

if __name__=='__main__':main()
