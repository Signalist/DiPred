"""Score all physical leads. Independent full-path references and same-history local references stay distinct."""
import numpy as np
import pandas as pd
import torch
from .core import *
from .data import measured,inventory

FRAMES=OUT/'frames'
BLOCKS=OUT/'blocks'
for p in (FRAMES,BLOCKS):p.mkdir(exist_ok=True)
TRAINED=('free','split','mean','free_fresh','split_fresh','corr_refit','strong_free','strong_split')
BASE=('simple','native','mean318','detach318','archived_direct')
HIST=('corr','corr_mean','corr_dynamic')

def save_gzip(frame,path,precision):
    temporary=path.with_name(path.name+'.tmp')
    frame.to_csv(temporary,index=False,float_format=precision,compression='gzip')
    temporary.replace(path)

def flatten(a):
    return a.transpose(1,2).flatten(2,3)

def physical_mean(a):
    return a.mean((-1,-2))

def to_np(a):
    return a.detach().cpu().numpy()

def centered(a):
    return a-a.mean(3,keepdim=True)

def residual_parts(p,reference,y):
    r=y-reference;d=p-reference
    rm=r.mean(3);dm=d.mean(3);rc=centered(r);dc=centered(d)
    m=lambda x: x.mean((-1,-2,-3))
    v=dict(A=m(2*r*d),Q=m(d.square()),A_mean=physical_mean(2*rm*dm),Q_mean=physical_mean(dm.square()),
           A_dyn=m(2*rc*dc),Q_dyn=m(dc.square()),ref_mse=m(r.square()))
    return v

def metrics(p,f,refs,y,h,meta):
    p,f,y=(a.double() for a in (p,f,y))
    err=y-p
    lead={k:physical_mean(v.square()) for k,v in dict(mse=err,dyn=centered(err)).items()}
    prev=torch.cat([torch.zeros_like(h[:,:,-1:]),flatten(err)],2)
    inc=prev.diff(dim=2).unflatten(2,(p.size(1),20)).transpose(1,2)
    lead['increment']=physical_mean(inc.square())
    lead['pred_power']=physical_mean(centered(p).square())
    lead['truth_power']=physical_mean(centered(y).square())
    r=y-refs['direct'].double();change=p-refs['direct'].double()
    lead['A_vs_direct']=physical_mean(2*r*change)
    lead['Q_vs_direct']=physical_mean(change.square())
    peak=p.abs().amax((-1,-2));flag=(~peak.isfinite())|(peak>100*h.abs().amax((1,2,3,4))[:,None,None,None])
    lead['peak']=peak;lead['failure']=flag
    n,k,c,t=lead['mse'].shape
    df=pd.DataFrame({key:to_np(v).reshape(-1) for key,v in lead.items()})
    df['file']=np.repeat([r['file'] for r in meta],k*c*t)
    df['start']=np.repeat([r['start'] for r in meta],k*c*t)
    df['channel']=np.tile(np.repeat(['u','v'],20),n*k)
    df['lead']=np.tile((np.arange(1,k*20+1).reshape(k,1,20)+np.zeros((1,2,1),int)).ravel(),n)
    stats={key:v.mean(3) for key,v in lead.items() if key not in ('peak','failure','A_vs_direct','Q_vs_direct')}
    stats['mean']=physical_mean(err.mean(3).square())
    stats['failed']=flag.any(3)
    stats['local_fixed_center_change_max']=(centered(p)-centered(f)).abs().amax((3,4,5))
    for name,ref in dict(refs,local=f).items():
        v=residual_parts(p,ref.double(),y)
        for k0,x in v.items():stats[name+'_'+k0]=x
        net=v['A']-v['Q']
        mask=net.isfinite()
        torch.testing.assert_close(net[mask],(v['ref_mse']-stats['mse'])[mask],atol=3e-10,rtol=1e-7)
        torch.testing.assert_close(net[mask],(v['A_mean']+v['A_dyn']-v['Q_mean']-v['Q_dyn'])[mask],atol=3e-10,rtol=1e-7)
    for iy in (0,1):
        for ix in (0,1):
            q=err[...,16*iy:16*(iy+1),32*ix:32*(ix+1)]
            stats[f'region{iy}{ix}']=q.square().mean((3,4,5))
    z=pd.DataFrame({key:to_np(v).reshape(-1) for key,v in stats.items()})
    for key in ('file','start','group','aoa','re'):z[key]=np.repeat([r[key] for r in meta],k*c)
    z['block']=np.tile(np.repeat(np.arange(1,k+1),2),n);z['channel']=np.tile(['u','v'],n*k)
    return df,z

def issue(e,x,n,k,models):
    v=list(e.issue(x,n,k,models.get(k)))
    return torch.stack([z[-1] for z in v],1),torch.stack([z[2] for z in v],1)

@torch.no_grad()
def run(role):
    configure();lock=json.loads((OUT/'study-lock.json').read_text())
    span=200 if role in ('fit','short_extra') else 600
    h,y,meta=measured(role,span)
    write_json(OUT/f'cases-{role}.json',meta)
    for seed in SEEDS:
        e=Engine(seed);models={k:load_net_fit(k,seed) for k in TRAINED}
        names=list(BASE+TRAINED)+(list(HIST) if seed==42 else [])
        chunks={k:([],[]) for k in names if not all((folder/f'{role}-{k}-{seed}.csv.gz').is_file() for folder in (FRAMES,BLOCKS))}
        if not chunks: continue
        for s in range(0,len(h),6):
            x=h[s:s+6].cuda();truth=y[s:s+6].cuda();n=span//20
            refs={}
            pairs=[('simple','simple'),('prior','mean318'),('direct',lock['strong_direct']),('archived','archived_direct')]+([('corr','corr')] if seed==42 else [])
            for label,method in pairs:
                if method not in refs: refs[method]=issue(e,x,n,method,models)
            references={label:refs[k][0] for label,k in pairs}
            for k,(lead,block) in chunks.items():
                p,f=refs[k] if k in refs else issue(e,x,n,k,models)
                a,b=metrics(p,f,references,truth,x,meta[s:s+6]);lead.append(a);block.append(b)
        for k,(lead,block) in chunks.items():
            save_gzip(pd.concat(lead),FRAMES/f'{role}-{k}-{seed}.csv.gz','%.9g')
            save_gzip(pd.concat(block),BLOCKS/f'{role}-{k}-{seed}.csv.gz','%.9g')
        print(role,seed,len(meta),span,flush=True)
if __name__=='__main__':
    import sys
    for role in sys.argv[1:] or ['fit','selection','historical22','locked12','short_extra']:run(role)
