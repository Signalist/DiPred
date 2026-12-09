"""B-only half-window observations and forecasts. The current truth is read after issue."""
import argparse
import hashlib
import json
import math
import numpy as np
import pandas as pd
import torch
from research.physical_state.score import Scores
from research.predictive_coupling.evaluate import KEYS,extra
from .cl_tape import tape
from .core import Endpoints, OUT, ROLES, cases, dump, sha
from .overlap import pix

ARMS=('late_only','unmeasured','direct','continuation','scrambled')
SEEDS=(42,7,109)

from .overlap_kernel import queries,inputs

def prior_map(device):
    # Unregularized direct and continuation spans coincide. With ridge, they
    # shrink toward the original strong publication or the two shifted issues.
    base=torch.zeros(60,40,device=device,dtype=torch.float64)
    for c in range(2):
        for j in range(10):
            base[20+10*c+j,20*c+j]=1
            base[40+10*c+j,20*c+10+j]=1
    return base

@torch.no_grad()
def fit():
    ep=Endpoints()
    seq,rows=cases('fit')
    preds=tape(seq,rows)
    stats={}
    rngs={k:np.random.RandomState(k) for k in SEEDS}
    for i in range(0,len(rows),5):
        uv=seq[i:i+5].cuda()
        h=uv[:,:,:20];prev=None
        for j in range(9):
            s=preds[i:i+len(h),j].cuda()
            fields=queries(ep.n,prev,h,s)
            y=uv[:,:,20*j+20:20*j+40]
            target=pix(y-s)
            ids={k:torch.as_tensor(rngs[k].choice(len(target),len(target)//4,replace=False),device='cuda') for k in SEEDS}
            for arm in ARMS:
                x=inputs(fields,arm,rows[i:i+len(h)],j)
                for seed,idx in ids.items():
                    v=x[idx].double();t=target[idx].double()
                    a,b=stats.get((arm,seed),(0,0))
                    stats[arm,seed]=(a+v.T@v,b+v.T@t)
            prev,h=h,y
    heads={}
    for (arm,seed),(xx,xy) in stats.items():
        ridge=torch.diag(.03*xx.diagonal().clamp_min(xx.diagonal().mean()*1e-4))
        prior=prior_map('cuda') if arm=='continuation' else torch.zeros_like(xy)
        heads[f'{arm}/{seed}']=torch.linalg.solve(xx+ridge,xy+ridge@prior).float().cpu()
    torch.save(heads,OUT/'staggered-B.pt')
    dump(OUT/'staggered-lock.json',dict(sha256=sha(OUT/'staggered-B.pt'),parent='4764c1b86',
        anchor='CL-7 on original measured protocol B histories',training='41 files, 9 windows, 25% pixels without replacement per seed, all three seeds, matched masks per arm',
        controls='late-only, both shifted origins without measurement, unrestricted direct vs continuation prior with same 2400 coefficients, per-origin time permutation of measured overlap; fixed 0.03 ridge',
        source_gate='Report every arm. Promote only if >3% paired dynamic and tail vs CL-7 and other locked incumbents, total degradation <=1%, replicated.'))

@torch.no_grad()
def evaluate(role):
    ep=Endpoints()
    heads=torch.load(OUT/'staggered-B.pt',map_location='cuda')
    seq,rows=cases(role)
    preds=tape(seq,rows)
    scores=Scores(rows)
    extras=[]
    for i in range(0,len(rows),5):
        uv=seq[i:i+5]
        initial=h=uv[:,:,:20].cuda();prev=None
        last={}
        for j in range(9):
            s=preds[i:i+len(h),j].cuda()
            fields=queries(ep.n,prev,h,s)
            issues={'CL-7':s}
            for arm in ARMS:
                v=inputs(fields,arm,rows[i:i+len(h)],j)
                for seed in SEEDS:
                    name=f'{arm}/{seed}'
                    d=(v@heads[name]).reshape(len(h),32,64,2,20).permute(0,3,4,1,2)
                    issues[name]=s+d
            y=uv[:,:,20*j+20:20*j+40].cuda()
            for name,p in issues.items():
                scores.add(i,j,name,p,y,initial)
                extras.extend(extra(p,y,last.get(name,initial[:,:,-1]),h[:,:,-1]).reshape(-1,3).tolist())
                last[name]=p[:,:,-1]
            prev,h=h,y
    d=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
    d[['phase','increment','boundary']]=extras
    d.to_csv(OUT/f'staggered-{role}-blocks.csv.gz',index=False,float_format='%.10g')
    pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']).to_csv(
        OUT/f'staggered-{role}-frames.csv.gz',index=False,float_format='%.10g')
    print(role,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('fit','evaluate'))
    ap.add_argument('roles',nargs='*')
    args=ap.parse_args()
    if args.action=='fit':fit()
    else:
        assert sha(OUT/'staggered-B.pt')==json.loads((OUT/'staggered-lock.json').read_text())['sha256']
        for role in args.roles or ROLES:evaluate(role)
