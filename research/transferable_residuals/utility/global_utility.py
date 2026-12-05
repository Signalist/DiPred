"""Cross-seed fit and deployment of six fitted directional coefficients over a measured path defect."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from dynamics import defects,restore_evolution
from defect_net import defect_directions
from utility_fit import device,preload,equal
from utility_eval import metrics
from issue_basis import ROOT


def build(z,w,delta):
    return defect_directions(z,w,delta)


def apply(z,w,delta,coeff):
    return w+(build(z,w,delta)*coeff[None,:,None,None,None,None]).sum(1)


def with_path(data,op,mode):
    z,w,s,e,rows=data
    # Optional no-sampling path is fixed before looking at its result.
    w=w if mode=='wide' else torch.zeros_like(w)
    d=[defects(op,z[i:i+4],w[i:i+4]) for i in range(0,len(z),4)]
    return w,torch.cat([x[0] for x in d]),torch.cat([x[1] for x in d])


def constants(z,w,d,e,rows):
    wt=torch.tensor(equal(rows),device=z.device,dtype=torch.float64)
    gram=z.new_zeros(6,6,dtype=torch.float64);rhs=z.new_zeros(6,dtype=torch.float64)
    for i in range(0,len(z),8):
        sl=slice(i,i+8)
        basis=build(z[sl],w[sl],d[sl]).flatten(2).double()
        y=(e[sl]-w[sl]).flatten(1).double()
        gram+=torch.einsum('b,bic,bjc->ij',wt[sl],basis,basis)/y.shape[1]
        rhs+=torch.einsum('b,bic,bc->i',wt[sl],basis,y)/y.shape[1]
    return torch.linalg.solve(gram+1e-6*gram.trace()*torch.eye(6,device=z.device),rhs).float()


@torch.inference_mode()
def run(seeds):
    device();tr=preload('fit');va=preload('source_selection')
    for seed in seeds:
        op=restore_evolution(seed)
        table={};raw=[];frames=[]
        for mode in ['wide','direct']:
            w,dd,kk=with_path(tr,op,mode)
            z,_,s,e,rows=tr
            beta={name:constants(z,w,d,e,rows) for name,d in [('evolution',dd),('kinematic',kk),('original_directions',dd*0)]}
            table[mode]={k:b.tolist() for k,b in beta.items()}
            for role,dat in [('fit',tr),('source_selection',va)]:
                z,issued,s,e,rows=dat
                if role=='source_selection':w,dd,kk=with_path(dat,op,mode)
                for j in range(0,len(z),8):
                    ix=slice(j,j+8)
                    ds={a:apply(z[ix],w[ix],(kk if a=='kinematic' else dd)[ix] if a!='original_directions' else dd[ix]*0,b) for a,b in beta.items()}
                    ds.update(strong=torch.zeros_like(w[ix]),wide=issued[ix])
                    for arm,d in ds.items():
                        values=metrics(e[ix],d,issued[ix])
                        arr=torch.stack(list(values.values()),1).cpu().numpy()
                        fr=(e[ix]-d).square().mean((1,3,4)).cpu().numpy()
                        for meta,x,ys in zip(rows[ix],arr,fr):
                            raw.append(dict(role=role,mode=mode,seed=seed,arm=arm,**meta,**dict(zip(values,x))))
                            if role=='source_selection':
                                frames.extend(dict(role=role,mode=mode,seed=seed,arm=arm,**meta,frame=t+1,mse=err) for t,err in enumerate(ys))
            print(seed,mode,flush=True)
        (ROOT/f'utility_coefficients_{seed}.json').write_text(json.dumps(table,indent=2))
        pd.DataFrame(raw).to_csv(ROOT/f'utility_global_{seed}_windows.csv.gz',index=False)
        pd.DataFrame(frames).to_csv(ROOT/f'utility_global_{seed}_frames.csv.gz',index=False)


def summary():
    p=pd.concat([pd.read_csv(f) for f in sorted(ROOT.glob('utility_global_*_windows.csv.gz'))])
    cols=['mse','early','late','first','mean','dynamic','lag1','lag4','negative_cost','positive_gain','harmful_window','alignment','power','net']
    by=p.groupby(['role','mode','arm','seed','re','file'])[cols].mean().reset_index()
    by.to_csv(ROOT/'utility_global_files.csv.gz',index=False)
    cond=by.groupby(['role','mode','arm','seed','re'])[cols].mean().reset_index()
    cond.to_csv(ROOT/'utility_global_conditions.csv',index=False)
    cond.groupby(['role','mode','arm','seed'])[cols].mean().to_csv(ROOT/'utility_global_scores.csv')
    f=by[by.role=='source_selection'].groupby(['mode','arm','re','file'])[cols].mean().reset_index()
    f['method']=f['mode']+'_'+f.arm
    rng=np.random.default_rng(68123);res=[]
    for c in ['mse','dynamic','negative_cost','positive_gain']:
        tab=f.pivot(index=['re','file'],columns='method',values=c)
        clusters=tab.index.get_level_values('re')
        ix=np.stack([rng.choice(np.flatnonzero(clusters==r),size=(8000,sum(clusters==r)),replace=True) for r in sorted(set(clusters))],1)
        for a in ['wide_evolution','direct_evolution']:
            for k in ['wide_wide','wide_strong','wide_kinematic','direct_kinematic','wide_original_directions','direct_original_directions','wide_evolution']:
                if k==a or tab[k].mean()==0:continue
                x,y=tab[a].values,tab[k].values
                boot=100*(1-x[ix].mean((1,2))/y[ix].mean((1,2)).clip(min=1e-20))
                res.append(dict(method=a,reference=k,metric=c,files=len(tab),wins=sum(x<y),gain=100*(1-x.mean()/y.mean()),
                           lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(res).to_csv(ROOT/'utility_global_pairs.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seeds',nargs='*',type=int)
    a=p.parse_args()
    if a.seeds:run(a.seeds)
    summary()
