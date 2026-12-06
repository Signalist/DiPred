"""Compare learned frequency-native prediction and ablations on existing recorded fields."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import HERE,REV,VALID,prepare,take,device,physical
from issue_spectral import SpectralIssue

DEVELOPMENT=('well_confirmation','well_replication','seoul','convection')
METRICS=['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr']

def zero_phase(_layer,_inputs,out):
    c=out.clone()
    c[:,5:8]=0
    c[:,13:16]=0
    return c

@torch.no_grad()
def run(roles):
    device()
    data,packs=prepare(roles)
    models={a:SpectralIssue(a) for a in ('phase','real','direct','history')}
    totals=[];split=[]
    for role in roles:
        names=packs[role]['rows']
        for i in range(0,len(names),8):
            idx=slice(i,i+8)
            x,z,y,h=take(data[role],idx)
            rs=[dict(r,role=role) for r in names[idx]]
            for arm,model in models.items():
                p,f,d,s=model.n(x,z,h,True)
                totals+=physical(rs,arm,p,y,h)
                j=torch.arange(11,device=x.device)
                group=(j[None,:]>=torch.tensor([0,1,4,8],device=x.device)[:,None])&(j[None,:]<torch.tensor([1,4,8,11],device=x.device)[:,None])
                for name,field in [('free',f),('spectral_direction',d)]:
                    q=torch.fft.rfft(field,dim=2,norm='ortho')
                    for block,mask in enumerate(group):
                        dd=torch.fft.irfft(q*mask[None,None,:,None,None],n=20,dim=2,norm='ortho')
                        means=torch.stack([v.square().flatten(1).mean(1) for v in (dd,p-h,y-h)],1)
                        alignment=((y-h)*dd).flatten(1).mean(1)
                        for rec,m,a in zip(rs,means.cpu().tolist(),alignment.cpu().tolist()):
                            split.append(dict(rec,arm=arm,branch=name,band=block,energy=m[0],total=m[1],residual=m[2],alignment=a))
            hook=models['phase'].n.decoder[-1].register_forward_hook(zero_phase)
            try:
                alternative=models['phase'].n(x,z,h)
            finally:
                hook.remove()
            totals+=physical(rs,'phase_without_imag',alternative,y,h)
            totals+=physical(rs,'base_history',h,y,h)
            totals+=physical(rs,'fforma6',z[:,:,0],y,h)
            totals+=physical(rs,'empirical',z[:,:,1],y,h)
    new=pd.DataFrame(totals)
    new.to_csv(HERE/'physical_leads.csv.gz',index=False)
    pd.DataFrame(split).to_csv(HERE/'spectral_band_by_window.csv.gz',index=False)
    key=['role','domain','file','arm']
    files=new.groupby(key)[METRICS].mean()
    for part,selector in [('first',new.lead==1),('early5',new.lead<=5),('late5',new.lead>=16)]:
        files[part]=new[selector].groupby(key).mse.mean()
    files.to_csv(HERE/'files.csv.gz')
    files.groupby(level=['role','domain','arm']).mean().to_csv(HERE/'domains.csv')
    prev=pd.read_csv(HERE.parent/'spatial_evaluation/file_scores_base1200.csv.gz')
    recognized=['linear','native','simple_refit','ridge','logit','plain_no_update','strong_direct','spatial_signed_42','spatial_history_42']
    prev=prev[prev.arm.isin(recognized)]
    paired=[]
    for (r,d),n in files.reset_index().groupby(['role','domain']):
        x=n.pivot(index='file',columns='arm',values=['mse','dynamic','first','early5','late5','lag1','lag4'])
        for scope in ('registered','content_sensitivity'):
            same=prev[(prev.role==r)&(prev.domain==d)&(prev.scope==scope)]
            if same.empty:continue
            y=same.pivot(index='file',columns='arm',values=['mse','dynamic','first','early5','late5','lag1','lag4'])
            assert set(y.index)<=set(x.index)
            joint=x.loc[y.index].join(y)
            rng=np.random.default_rng(2306)
            sample=rng.integers(0,len(joint),size=(4096,len(joint)))
            for kind in joint.columns.get_level_values(0).unique():
                q=joint[kind]
                a=q.phase.to_numpy()
                for name in q:
                    b=q[name].to_numpy()
                    gain=100*(1-a.mean()/b.mean())
                    ci=np.quantile(100*(1-a[sample].mean(1)/b[sample].mean(1)),[.025,.975]) if len(q)>1 else [float('nan'),float('nan')]
                    paired.append(dict(role=r,domain=d,scope=scope,metric=kind,reference=name,gain=gain,lo=ci[0],hi=ci[1],files=len(a),mean=a.mean(),ref_mean=b.mean()))
    pd.DataFrame(paired).to_csv(HERE/'paired.csv.gz',index=False)

    x,z,y,h=take(data['source_selection'],slice(0,1))
    hist=models['history'];a=hist.from_fields(x,z)
    alt=z.clone();alt[:,:,4:]*=3
    assert torch.equal(a,hist.from_fields(x,alt))
    p=models['phase'];ref=p.from_fields(x,z)
    assert float((ref-p.from_fields(x,alt)).abs().max())>1e-5
    checked=[]
    for arm,model in models.items():
        cached=model.from_fields(x,z)
        speeds=[]
        for _ in range(5):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            u=model(x)
            torch.cuda.synchronize()
            speeds.append((time.perf_counter()-t0)*1000)
        diff=float((u-cached).abs().max())
        assert torch.allclose(u,cached,rtol=3e-3,atol=3e-5)
        checked.append(dict(arm=arm,batch=1,median_latency_ms=float(np.median(speeds)),max_abs_error=diff,denoises=0 if arm=='history' else 4))
    pd.DataFrame(checked).to_csv(HERE/'issue_audit.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roles',nargs='*',choices=VALID+DEVELOPMENT)
    a=p.parse_args();run(a.roles or VALID+DEVELOPMENT)
