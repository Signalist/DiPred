"""Score physical outputs with one common interface; preserve all trajectories, leads and windows."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from campaign_tables import paired
from physical_metrics import rows as physical_rows
from dataset_v5 import ROOT,iterdata,Reference
from fit_state import device
from spectral_state import prior_fields,restore_parts,terms,Transfer

@torch.no_grad()
def score(role,family,tag,arms,seeds):
    device();ref=Reference();hist=restore_parts('learned_risk',42)
    if family=='spec':
        nets={}
        for arm in arms:
            for seed in seeds:
                n=Transfer(arm).cuda().eval()
                n.load_state_dict(torch.load(ROOT/f'spec_{arm}_{tag}_{seed}.pt')['weights']);nets[arm,seed]=n
    elif family=='anchor':
        from anchored_transfer import AnchorBatch
        nets=AnchorBatch(arms,seeds,tag)
    else:
        from transport_stencil import StencilBatch
        nets=StencilBatch(arms,seeds,tag)
    allrows=[]
    for raw,meta in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')]
        q=ref(x,b,v);h,e=prior_fields(hist,x)
        preds=dict(native=b,strong=v,biv=q,history=h,empirical=e,mean=x.mean(2,keepdim=True).expand_as(x),last=x[:,:,-1:].expand_as(x))
        for k in ('linear','simple'):
            if k in raw:preds[k]=raw[k].cuda()
        if family=='spec':
            for noq in (False,True):
                use=[(a,s) for a,s in nets if (a=='x_only')==noq]
                if not use:continue
                base,f,p,scale=terms(x,e if noq else q,h,e)
                for a,s in use:
                    ff,pp=f,p
                    if a=='mismatch':
                        ff=f.clone();ff[...,14:]=f[...,14:].roll(7,-3);pp=p.clone();pp[...,5:7]=p[...,5:7].roll(7,-3)
                    delta=nets[a,s](ff,pp)*scale
                    preds[f'{a}_{s}']=e+torch.fft.irfft2(delta,s=x.shape[-2:],norm='ortho')
        else:preds.update(nets(x,q,h,e))
        for k,p in preds.items():
            assert p.shape==y.shape and p.isfinite().all(),k
            allrows+=physical_rows(meta,k,p,y,e)
    df=pd.DataFrame(allrows);name=f'{family}_{tag}_{role}';df.to_csv(ROOT/f'{name}_leads.csv.gz',index=False)
    seeded=pd.concat([df,*[df[df.arm.isin([f'{a}_{s}' for s in seeds])].assign(arm=a) for a in arms]])
    summary=seeded.groupby(['domain','file','arm'])[['mse','mean_field','dynamic','lag1','lag4','dot','energy','fluctuation','fluct_corr']].mean().groupby(['domain','arm']).mean()
    summary.to_csv(ROOT/f'{name}_scores.csv')
    result=[]
    for (domain,rate),part in seeded.groupby(['domain','rate']):
        for seg,d in [('all',part),('first',part[part.lead==1]),('early',part[part.lead<=5]),('late',part[part.lead>15])]:
            for metric in (['mse','dynamic','lag1','lag4'] if seg=='all' else ['mse']):
                z=d.groupby(['file','arm'])[metric].mean().unstack()
                for cand in arms:
                    for base in ['native','simple','strong','linear','biv','history','empirical','spectral_history','last','mean',*arms]:
                        if base in z and cand!=base:
                            result.append(dict(domain=domain,rate=rate,segment=seg,metric=metric,arm=cand,base=base,**paired(z[cand],z[base])))
    pd.DataFrame(result).to_csv(ROOT/f'{name}_pairs.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');p.add_argument('--arms',nargs='+',default=['signed','square','x_only','mismatch']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--tag',default='orig');p.add_argument('--family',choices=['spec','stencil','anchor'],default='spec')
    a=p.parse_args()
    for role in a.roles:score(role,a.family,a.tag,a.arms,a.seeds)
