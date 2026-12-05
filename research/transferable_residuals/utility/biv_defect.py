"""Point correction around a fixed direct BIV forecast; training targets are real residuals only."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from issue_basis import ROOT
sys.path.insert(0,str(ROOT.parent/'mean'))
from mean_model import restore as restore_biv,checkpoint as biv_checkpoint
from dynamics import raw,context,restore_evolution
from utility_rebuttal import channels
from utility_fit import device,preload,equal
from global_utility import apply,constants
from utility_eval import metrics
from state_data import UNIT,file_hash


def paths(z,w):
    x,v=raw(z);path=v+w
    seq=torch.cat((x[:,:,-4:],path),2)
    h=context(seq[:,:,:-1])
    change=(seq[:,:,4:]-seq[:,:,3:-1]).transpose(1,2).flatten(0,1)
    return h,change


def direction(arm,z,w,op,linear):
    if arm=='original':return torch.zeros_like(w)
    hist,delta=paths(z,w)
    prev=hist[:,:,-1]-hist[:,:,-2]
    if arm=='evolution':pred=torch.cat([op(h) for h in hist.split(24)])
    elif arm=='linear':pred=prev+UNIT*F.conv2d(channels(hist),linear['kernel'],linear['bias'],padding=3)
    elif arm=='kinematic':pred=prev
    else:raise ValueError(arm)
    return (pred-delta).unflatten(0,(len(w),20)).transpose(1,2)


class BIVReadout:
    """Returns physical d=forecast−v from same-window z,s; optional w is fixed BIV d."""
    def __init__(self,arm='evolution',seed=42):
        self.arm=arm
        self.biv=restore_biv('biv',seed,2250)
        self.op=restore_evolution(seed) if arm=='evolution' else None
        self.linear=torch.load(ROOT/'utility_linear_transition.pt',map_location='cuda') if arm=='linear' else None
        co=json.loads((ROOT/f'utility_biv_{seed}_coefficients.json').read_text())['coefficients']
        self.co=torch.tensor(co.get(arm,0.),device='cuda')

    @torch.inference_mode()
    def __call__(self,z,s,w=None):
        w=self.biv.location(z,s) if w is None else w
        if self.arm=='biv':return w
        if self.arm=='strong':return torch.zeros_like(w)
        if self.arm=='shrink':return self.co*w
        return apply(z,w,direction(self.arm,z,w,self.op,self.linear),self.co)


def bpath(data,m):
    z,_,s,e,rows=data
    return torch.cat([m.location(z[j:j+6],s[j:j+6]) for j in range(0,len(z),6)])


def all_direction(a,z,w,op,linear):
    return torch.cat([direction(a,z[j:j+5],w[j:j+5],op,linear) for j in range(0,len(z),5)])


@torch.inference_mode()
def run(seeds):
    device();tr=preload('fit');va=preload('source_selection')
    linear=torch.load(ROOT/'utility_linear_transition.pt',map_location='cuda')
    for seed in seeds:
        m=restore_biv('biv',seed,2250);op=restore_evolution(seed)
        w=bpath(tr,m);z,_,s,e,rows=tr
        weights=torch.as_tensor(equal(rows),device='cuda',dtype=torch.float64)
        vp=weights@w.square().flatten(1).mean(1).double()
        cross=weights@(e*w).flatten(1).mean(1).double()
        co={'shrink':(cross/vp).clamp(0,1).float()}
        for arm in ['evolution','linear','kinematic','original']:
            d=all_direction(arm,z,w,op,linear)
            co[arm]=constants(z,w,d,e,rows)
            del d
        # Freeze this payload before the source labels are scored.
        receipt=dict(seed=seed,step=2250,biv_sha256=file_hash(biv_checkpoint('biv',seed,2250)),
            evolution_sha256=file_hash(ROOT/('utility_evolution.pt' if seed==42 else f'utility_evolution_{seed}.pt')),
            linear_sha256=file_hash(ROOT/'utility_linear_transition.pt'),unconstrained_scalar=float(cross/vp),
            coefficients={k:v.tolist() for k,v in co.items()})
        (ROOT/f'utility_biv_{seed}_coefficients.json').write_text(json.dumps(receipt,indent=2))
        print('FROZEN',seed,flush=True)
        records=[];frames=[]
        for role,data in [('fit',tr),('source_selection',va)]:
            z,_,s,e,rows=data
            if role!='fit':w=bpath(data,m)
            for j in range(0,len(z),6):
                sl=slice(j,j+6);zz,ww,ee=z[sl],w[sl],e[sl]
                pred={k:apply(zz,ww,direction(k,zz,ww,op,linear),co[k]) for k in ['evolution','kinematic','linear','original']}
                pred.update(biv=ww,shrink=co['shrink']*ww,strong=torch.zeros_like(ww))
                for arm,out in pred.items():
                    vs=metrics(ee,out,ww)
                    arr=torch.stack(list(vs.values()),1).cpu().numpy()
                    frm=(ee-out).square().mean((1,3,4)).cpu().numpy()
                    for meta,v,fr in zip(rows[sl],arr,frm):
                        records.append(dict(role=role,arm=arm,seed=seed,**meta,**dict(zip(vs,v))))
                        if role=='source_selection':
                            frames.extend(dict(role=role,arm=arm,seed=seed,**meta,frame=t+1,mse=a) for t,a in enumerate(fr))
        pd.DataFrame(records).to_csv(ROOT/f'utility_biv_{seed}_windows.csv.gz',index=False)
        pd.DataFrame(frames).to_csv(ROOT/f'utility_biv_{seed}_frames.csv.gz',index=False)
        print('scored',seed,flush=True)


def summarize():
    df=pd.concat(pd.read_csv(p) for p in sorted(ROOT.glob('utility_biv_*_windows.csv.gz')))
    cols=['mse','dynamic','mean','early','late','first','lag1','lag4','alignment','power','positive_gain','negative_cost','harmful_window','net']
    by=df.groupby(['role','arm','seed','re','file'])[cols].mean().reset_index()
    by.to_csv(ROOT/'utility_biv_files.csv.gz',index=False)
    by.groupby(['role','arm','seed','re'])[cols].mean().groupby(['role','arm','seed']).mean().to_csv(ROOT/'utility_biv_scores.csv')
    src=by[by.role=='source_selection'].groupby(['arm','re','file'])[cols].mean().reset_index()
    out=[]
    for col in ['mse','dynamic','negative_cost','positive_gain','lag1','lag4']:
        t=src.pivot(index=['re','file'],columns='arm',values=col)
        rr=t.index.get_level_values('re')
        rng=np.random.default_rng(51903)
        inds=np.stack([rng.choice(np.flatnonzero(rr==r),(8000,sum(rr==r)),replace=True) for r in sorted(set(rr))],1)
        for ref in ['strong','biv','shrink','original','kinematic','linear']:
            a,b=t.evolution.values,t[ref].values
            if b.mean()==0:continue
            boot=100*(1-a[inds].mean((1,2))/b[inds].mean((1,2)).clip(1e-20))
            out.append(dict(reference=ref,metric=col,files=len(t),wins=sum(a<b),score=a.mean(),reference_score=b.mean(),
                        gain=100*(1-a.mean()/b.mean()),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(out).to_csv(ROOT/'utility_biv_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seeds',type=int,nargs='*');a=p.parse_args()
    if a.seeds:run(a.seeds)
    summarize()
