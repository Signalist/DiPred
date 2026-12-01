"""Unrestricted-in-cost source comparators for the intentionally short neural previews."""
import sys
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .data import OUT,WEIGHTS,SEEDS,cases,read,save
from .references import Native,Reference
from .rollout import transition
GRID=[(p,m) for p in (0,1,2,3,4,5,6,8,10,15,20,40,60) for m in (0,1,2,3,4,6,8,12,16) if p+m<=60]

@torch.inference_mode()
def compare(domain,grid,H):
    rows=cases(domain+'_dev');ref=Reference(domain);seen=[]
    for seed in SEEDS:
        native=Native(domain,seed)
        for i in range(0,len(rows),5):
            group=rows[i:i+5];x=read(group,0,20);y=read(group,20,H)
            path=ref.build(x,H)['R'];sc=native.scale(x)
            native_h=x;states={}
            base=(y-path).square().mean((1,3,4)).reshape(len(x),H//20,20).mean(2)
            costs=base[None].expand(len(grid),-1,-1).clone()
            for j in range(min(H//20,max(p+m for p,m in grid))):
                r=path[:,:,20*j:20*j+20]
                target=y[:,:,20*j:20*j+20]
                pure=native(native_h,sc)
                # Candidates in their shared native prefix can reuse a single predictor call.
                live=[k for k,plan in enumerate(grid) if 0<transition(j,plan)<1 and plan[0]<j]
                separate={}
                if live:
                    hist=torch.cat([states[k] for k in live]);ss=sc.repeat(len(live),1,1,1,1)
                    b=torch.cat([native(v,s) for v,s in zip(hist.split(32),ss.split(32))])
                    separate=dict(zip(live,b.split(len(x))))
                for k,plan in enumerate(grid):
                    g=transition(j,plan)
                    if g<1:
                        b=separate.get(k,pure);v=b+g*(r-b);states[k]=v
                        costs[k,:,j]=(v-target).square().mean((1,2,3,4))
                native_h=pure
            for (p,m),v in zip(grid,costs.cpu().numpy()):
                for rr,z in zip(group,v):
                    seen.append((seed,rr['re'],rr['file'],rr['start'],p,m,float(z[:10].mean()),float(z[8:10].mean()),float(z.mean())))
    cols=['seed','re','file','start','prefix','mixed','early','tail','overall']
    return pd.DataFrame(seen,columns=cols)

def mean(df):
    return df.groupby(['prefix','mixed','re'])[['early','tail','overall']].mean().groupby(level=[0,1]).mean()

def fit(domain):
    init=compare(domain,GRID,200);cost=mean(init)
    init.to_csv(OUT/f'wide_source_grid_{domain}.csv.gz',index=False)
    choices={}
    for key,mixed in [('hard',False),('smooth',True)]:
        totals={x:cost.loc[x,['early','tail']].mean() for x in GRID if bool(x[1])==mixed}
        cutoff=min(totals.values())
        choices[key]=[k for k in totals if totals[k]<=cutoff*(1+1e-6)]
    tied=sorted(set(k for ls in choices.values() for k in ls))
    late=compare(domain,tied,800);late.to_csv(OUT/f'wide_source_tiebreak_{domain}.csv.gz',index=False)
    long=mean(late)
    stored={k:sorted(v,key=lambda key:(long.loc[key,'overall'],sum(key),key))[0] for k,v in choices.items()}
    save(WEIGHTS/f'wide_{domain}.json',stored)
    print(domain,stored,flush=True)
if __name__=='__main__':
    configure();fit(sys.argv[1])
