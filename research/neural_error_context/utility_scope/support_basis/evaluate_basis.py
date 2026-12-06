"""Verify physical scoring of the learned support basis and exact-window benchmarks."""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from basis_data import HERE,MATCH,VALID,ARMS,mechanics,pack,device
from issue_support_basis import BasisIssue
from physical_metrics import rows as physical_rows
from state_data import digest

REF=HERE.parent/'spatial_evaluation'
IDS=['role','domain','file']
METRICS=['mse','dynamic','mean_field','lag1','lag4','energy','dot','fluctuation','fluct_corr']

@torch.no_grad()
def verify():
    parts,meta=pack('source_selection')
    o,z,y=[a[:1].cuda() for a in parts[:3]]
    model=BasisIssue()
    p=model.from_fields(o,z)
    latency=[]
    for _ in range(4):
        torch.cuda.synchronize()
        start=time.perf_counter()
        out=model(o)
        torch.cuda.synchronize()
        latency.append(1000*(time.perf_counter()-start))
    assert torch.allclose(out,p,rtol=3e-3,atol=3e-5)
    pd.DataFrame([dict(denoises=4,batch=1,cache_max=float((out-p).abs().max()),issue_ms=np.median(latency),
                       x_sha=digest(o))]).to_csv(HERE/'issue_audit.csv',index=False)

@torch.no_grad()
def run(seed,budget):
    device()
    models={tag:BasisIssue(tag,seed,budget,live=False) for tag in ARMS}
    out=[]
    for role in VALID:
        for (base,dirs,cues),y,_,meta in mechanics(role):
            rs=[dict(r,role=role) for r in meta]
            out+=physical_rows(rs,'affine_base',base,y,base)
            for arm,net in models.items():
                p=net.from_moments(base,dirs[arm],cues[arm])
                out+=physical_rows(rs,arm,p,y,base)
        print(role,flush=True)
    raw=pd.DataFrame(out)
    raw.to_csv(HERE/'physical_leads.csv.gz',index=False)
    keys=IDS+['arm']
    f=raw.groupby(keys)[METRICS].mean()
    for tag,mask in [('early5',raw.lead<=5),('late5',raw.lead>=16)]:
        f[tag]=raw[mask].groupby(keys).mse.mean()
    f.to_csv(HERE/'file_scores.csv.gz')
    f.groupby(level=['role','domain','arm']).mean().to_csv(HERE/'domains.csv')
    raw.groupby(keys+['lead']).mse.mean().groupby(level=['role','domain','arm','lead']).mean().to_csv(HERE/'curves.csv')
    ext=pd.read_csv(REF/'file_scores_base1200.csv.gz')
    ext=ext[(ext.role.isin(VALID))&(ext.scope.eq('registered'))&ext.arm.isin(['ridge','logit','plain_no_update','fforma6','spatial_history_42','spatial_signed_42','native','strong_direct','simple_refit','affine'])]
    previous=pd.read_csv(MATCH/'files.csv.gz')
    previous=previous[(previous.role.isin(VALID))&previous.arm.isin(['shared','pool','no_error','history','blend'])].assign(arm=lambda d:'retrieval_'+d.arm)
    cols=['mse','dynamic','early5','late5','mean_field','lag1','lag4']
    ext=pd.concat((previous,ext),ignore_index=True)
    compare=pd.concat((f.reset_index(),ext),ignore_index=True)
    contrasts=[]
    for (r,d),val in compare.groupby(['role','domain']):
        tab=val.pivot(index='file',columns='arm',values=cols)
        assert tab.notna().all().all()
        old_gap=(tab.mse.affine_base-tab.mse.affine).abs().max()
        assert old_gap<3e-6,(r,d,old_gap)
        rng=np.random.default_rng(511)
        ix=rng.integers(0,len(tab),(4000,len(tab)))
        for m in cols:
            t=tab[m]
            a=t.signed.to_numpy()
            for ref in t:
                b=t[ref].to_numpy()
                g=100*(1-a.mean()/b.mean())
                lo,hi=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975])
                contrasts.append(dict(role=r,domain=d,metric=m,reference=ref,gain=g,lo=lo,hi=hi,files=len(t)))
    pd.DataFrame(contrasts).to_csv(HERE/'contrasts.csv',index=False)
    verify()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    run(a.seed,a.budget)
