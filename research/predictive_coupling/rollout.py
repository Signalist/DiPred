"""On-policy protocol A with per-origin isolation of numerical failure and resumable scores."""
import argparse
import hashlib
import json
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from research.physical_state.data import Bases, ROLES, read_cases
from research.physical_state.score import Scores
from .evaluate import KEYS, correct, extra, models
from .fit import HERE,OUT

CACHE=HERE.parents[1]/'.cache'/'predictive-coupling-scores'

def numerical(exc):
    site=traceback.extract_tb(exc.__traceback__)[-1]
    if isinstance(exc, AssertionError):
        return site.filename.endswith('combine_data.py') and site.name=='meta'
    return any(x in str(exc).lower() for x in ('singular','not finite','finite physical','not positive-definite',
                                               'ill-conditioned','non-finite'))

@torch.no_grad()
def advance(base,model,initial,h,r,group,j):
    try:
        b=base.e.native(h.contiguous())
        p=base.issue('affine_mask',initial,h,j)
        q=correct(model,h,r,b,p,j,group)
    except (RuntimeError,ValueError,AssertionError) as exc:
        if not numerical(exc):
            raise
        if len(h)==1:
            site=traceback.extract_tb(exc.__traceback__)[-1]
            why=f'{type(exc).__name__} in {Path(site.filename).name}:{site.name}'
            return torch.zeros_like(h),torch.zeros_like(h),[why]
        cut=len(h)//2
        left=advance(base,model,initial[:cut],h[:cut],r[:cut],group[:cut],j)
        right=advance(base,model,initial[cut:],h[cut:],r[cut:],group[cut:],j)
        return torch.cat([left[0],right[0]]),torch.cat([left[1],right[1]]),left[2]+right[2]
    valid=(q.isfinite() & b.isfinite()).flatten(1).all(1).tolist()
    return q,b,[None if ok else 'nonfinite issued or native field' for ok in valid]

@torch.no_grad()
def score_arm(base,model,arm,seq,rows):
    scores=Scores(rows)
    extras=[]
    failures=[]
    for i in range(0,len(rows),8):
        group=rows[i:i+8]
        initial=seq[i:i+len(group),:,:20].cuda().contiguous()
        h=initial.clone()
        r=torch.zeros_like(h)
        live=list(range(len(group)))
        issued=[]
        for j in range(9):
            field=torch.zeros_like(initial)
            ok=[]
            if live:
                q,b,why=advance(base,model,initial[live],h[live],r[live],[group[n] for n in live],j)
                for k,n in enumerate(live):
                    if why[k] is None:
                        field[n]=q[k]
                        r[n]=q[k]-b[k]
                        ok.append(n)
                    else:
                        failures.append([arm,group[n]['file'],group[n]['start'],j+1,why[k]])
            live=ok
            h=field
            valid=np.zeros(len(group),dtype=bool)
            valid[live]=True
            issued.append((field,valid))
        prev_p=prev_y=initial[:,:,-1]
        for j,(p,valid) in enumerate(issued):
            # Only here, after all 9 publication attempts, is any future label read.
            y=seq[i:i+len(group),:,20*j+20:20*j+40].cuda()
            scores.add(i,j,arm,p,y,initial)
            metrics=extra(p,y,prev_p,prev_y)
            metrics[~valid]=np.inf
            extras.extend(metrics.reshape(-1,3).tolist())
            for n in np.flatnonzero(~valid):
                for channel in range(2):
                    k=-(len(group)-n)*2+channel
                    record=scores.blocks[k]
                    scores.blocks[k]=(*record[:7],*([np.inf]*(len(scores.keys)-1)),1.)
                    for t in range(20):
                        ix=k*20+t
                        scores.frames[ix]=(*scores.frames[ix][:-1],np.inf)
            prev_p,prev_y=p[:,:,-1],y[:,:,-1]
    blocks=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
    blocks[['phase_dynamic','increment','boundary']]=extras
    frames=pd.DataFrame(scores.frames,columns=KEYS+['frame','mse'])
    return blocks,frames,pd.DataFrame(failures,columns=['arm','file','start','first_unissued_block','reason'])

def run(roles):
    base=Bases()
    arms=models('A')
    # The independent direct solver produced identical complex64 coefficient tensors.
    assert torch.equal(arms['spectral'].w,arms['spectral_direct'].w)
    for role in roles:
        seq,rows=read_cases(role)
        stamp=hashlib.sha256(Path(__file__).read_bytes()+(HERE/'fit-lock.json').read_bytes()+
                             ''.join(row['window_sha'] for row in rows).encode()).hexdigest()[:16]
        directory=CACHE/stamp
        directory.mkdir(parents=True,exist_ok=True)
        tables=[[],[],[]]
        for arm,model in arms.items():
            duplicate=arm=='spectral_direct'
            key='spectral' if duplicate else arm.replace('/','-')
            path=directory/(key+'.pkl')
            if path.exists():
                parts=pd.read_pickle(path)
            else:
                parts=score_arm(base,model,arm,seq,rows)
                tmp=path.with_suffix('.tmp')
                pd.to_pickle(parts,tmp)
                tmp.replace(path)
            for dest,df in zip(tables,parts):
                dest.append(df.assign(arm=arm) if duplicate else df)
            print(role,arm,'unissued origins',len(parts[2]),flush=True)
        for group,suffix in zip(tables,('blocks','frames','failures')):
            pd.concat(group,ignore_index=True).to_csv(OUT/f'long-{role}-A-{suffix}.csv.gz',
                                                      index=False,float_format='%.10g')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('roles',nargs='*')
    args=ap.parse_args()
    run(args.roles or ROLES)
