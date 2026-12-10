"""Score frozen source fits on named already-open roles, with exact file pairing."""
import argparse
import time
import numpy as np
import pandas as pd
import torch

from train import ARMS,HERE,spatial,configure,device,validation
from issue_dynamic import DynamicIssue
from physical_metrics import rows as physical
from issued import bundle

ROLES=[*spatial.VAL,'well_confirmation','well_replication','seoul','convection']
METRICS=['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr']
COLS=['first','first5','last5']

@torch.no_grad()
def run(roles,seeds,budget):
    device()
    sets,packs=configure(roles)
    metadata={r:p['rows'] for r,p in packs.items()}
    candidates={}
    full=[]
    for s in seeds:
        for a in ARMS:
            model=DynamicIssue(a,s,budget)
            candidates[a,s]=model
            data=validation(model.n,sets,metadata,emit=True)
            full.append(data.assign(arm=f'{a}_{s}'))
    obs=bundle('source_selection')
    start=obs['data'][0][:1].cuda()
    fields=obs['data'][1][:1].cuda()
    times=[]
    for a in ('signed','none','history'):
        m=candidates[a,seeds[0]]
        cached=m.from_fields(start,fields)
        durations=[]
        for _ in range(5):
            torch.cuda.synchronize()
            t=time.perf_counter()
            actual=m(start)
            torch.cuda.synchronize()
            durations.append((time.perf_counter()-t)*1e3)
        max_gap=float((actual-cached).abs().max())
        assert torch.allclose(actual,cached,rtol=3e-3,atol=3e-5)
        times.append(dict(arm=a,batch=1,median_issue_ms=np.median(durations),max_cached_error=max_gap,denoises=0 if a=='history' else 4))
    pd.DataFrame(times).to_csv(HERE/'issue_audit.csv',index=False)
    base=[]
    for r,rs in metadata.items():
        _,z,y,_,_,h=sets[r]
        for i in range(0,len(rs),6):
            s=slice(i,i+6)
            for name,field in [('frozen_history_affine',h[s]),('fforma6',z[s,:,0])]:
                base.extend(dict(q,role=r) for q in physical(rs[s],name,field,y[s],h[s]))
    data=pd.concat(full+[pd.DataFrame(base)],ignore_index=True)
    data.to_csv(HERE/'physical_leads.csv.gz',index=False)
    keys=['role','domain','file','arm']
    f=data.groupby(keys)[METRICS].mean()
    for field,ix in [('first',data.lead==1),('first5',data.lead<=5),('last5',data.lead>=16)]:
        f[field]=data[ix].groupby(keys).mse.mean()
    assert len(f.index.get_level_values('arm').unique())==len(full)+2
    f.to_csv(HERE/'file_scores.csv.gz')
    f.groupby(['role','domain','arm']).mean().to_csv(HERE/'domain_scores.csv')
    lines=data.groupby(keys+['lead']).mse.mean().groupby(['role','domain','arm','lead']).mean()
    lines.to_csv(HERE/'lead_curves.csv')
    directory=HERE.parent/'spatial_evaluation'
    old=pd.read_csv(directory/'file_scores_base1200.csv.gz').rename(columns=dict(early5='first5',late5='last5'))
    old=old[old.arm.isin(['plain_no_update','logit','ridge','spatial_signed_42','strong_direct','native','simple_refit'])]
    paired=[]
    for (r,d),rows in f.reset_index().groupby(['role','domain']):
        for scope in ['registered','content_sensitivity']:
            prev=old[(old.role==r)&(old.domain==d)&(old.scope==scope)]
            pivot=rows.pivot(index='file',columns='arm',values=METRICS+COLS)
            if not prev.empty:
                anc=prev.pivot(index='file',columns='arm',values=METRICS+COLS)
                assert set(anc.index)<=set(pivot.index)
                pivot=pivot.join(anc,how='inner')
            elif scope!='registered':continue
            tag=f'signed_{seeds[0]}'
            for metric in ['mse','dynamic','first','first5','last5','lag1','lag4']:
                view=pivot[metric]
                for name in view:
                    a,b=view[tag].to_numpy(),view[name].to_numpy()
                    if b.mean()==0:continue
                    ix=np.random.default_rng(228).integers(0,len(a),(4096,len(a)))
                    bounds=np.quantile(100*(1-a[ix].mean(1)/b[ix].mean(1)),[.025,.975]) if len(a)>1 else [np.nan,np.nan]
                    paired.append(dict(role=r,domain=d,scope=scope,candidate=tag,reference=name,metric=metric,files=len(a),
                                       mse=a.mean(),ref_mse=b.mean(),wins=(a<b).sum(),gain=100*(1-a.mean()/b.mean()),lo=bounds[0],hi=bounds[1]))
    pd.DataFrame(paired).to_csv(HERE/'pairs.csv.gz',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roles',nargs='+',choices=ROLES,default=ROLES)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    p.add_argument('--budget',type=int,default=1200)
    args=p.parse_args()
    run(args.roles,args.seeds,args.budget)
