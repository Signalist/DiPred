"""Point, within-window dynamics, file paired harms, true-direction diagnostic ceiling."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from issue_basis import ROOT,UNIT
from fit_state import device
from utility_net import dirs,dictionary,moments,solve,restore,tiles
from utility_fit import preload,equal,score


def fit_constants(tr):
    z,w,s,e,rows=tr
    weights=torch.as_tensor(equal(rows),device='cuda',dtype=torch.float64)
    reg=torch.zeros(4,4,device='cuda',dtype=torch.float64)
    resp=torch.zeros(4,device='cuda',dtype=torch.float64)
    dot=power=0
    for i in range(0,len(e),8):
        ix=slice(i,i+8)
        a=dirs(z[ix],w[ix]).flatten(2).double()
        reg+=torch.einsum('b,bic,bjc->ij',weights[ix],a,a)/a.shape[-1]
        resp+=torch.einsum('b,bic,bc->i',weights[ix],a,(e[ix]-w[ix]).flatten(1).double())/a.shape[-1]
        dot+=weights[ix]@((e[ix]*w[ix]).flatten(1).mean(1).double())
        power+=weights[ix]@(w[ix].square().flatten(1).mean(1).double())
    beta=torch.linalg.solve(reg+reg.trace()*1e-6*torch.eye(4,device='cuda'),resp).float()
    return float(dot/power),beta


def metrics(e,d,w):
    err=e-d
    within=err-err.mean(2,keepdim=True)
    dr=d-w
    dims=(1,2,3,4)
    avg=lambda x:x.mean(dims)
    utility=avg(2*e*d-d.square())
    wr=avg(2*e*w-w.square())
    return dict(mse=avg(err.square()),early=avg(err[:,:,:5].square()),late=avg(err[:,:,-5:].square()),first=avg(err[:,:,:1].square()),
                dynamic=avg(within.square()),mean=avg(err.mean(2,keepdim=True).square()),
                lag1=avg(err.diff(dim=2).square()),lag4=avg((err[:,:,4:]-err[:,:,:-4]).square()),
                alignment=2*avg(e*d),power=avg(d.square()),net=utility,
                change_alignment=2*avg((e-w)*dr),change_power=avg(dr.square()),change_net=utility-wr,
                harmful_window=(utility<0).float(),positive_gain=utility.clamp_min(0),negative_cost=(-utility).clamp_min(0))


def summarize():
    p=pd.read_csv(ROOT/'utility_windows.csv.gz')
    cols=['mse','first','early','late','dynamic','mean','lag1','lag4','alignment','power','net','change_alignment','change_power','change_net','harmful_window','positive_gain','negative_cost']
    files=p.groupby(['role','arm','seed','re','file'])[cols].mean().reset_index()
    files.to_csv(ROOT/'utility_files.csv',index=False)
    f=files.groupby(['role','arm','seed','re'])[cols].mean().reset_index()
    f.to_csv(ROOT/'utility_conditions.csv',index=False)
    f.groupby(['role','arm','seed'])[cols].mean().to_csv(ROOT/'utility_scores.csv')
    rng=np.random.default_rng(99072)
    pairs=[]
    for role,part in files.groupby('role'):
        # Float-field models share all files; average training seeds before resampling.
        f=part.groupby(['arm','re','file'])[cols].mean().reset_index()
        for metric in ['mse','dynamic','lag1','lag4','positive_gain','negative_cost']:
            wide=f.pivot(index=['re','file'],columns='arm',values=metric)
            for arm in wide:
                for ref in ['strong','wide','direct','mixmse','global4','shrink','utility']:
                    if ref==arm or ref not in wide:continue
                    a,b=wide[arm],wide[ref]
                    ix=np.stack([rng.choice(np.flatnonzero(wide.index.get_level_values(0)==r),(6000,sum(wide.index.get_level_values(0)==r)),replace=True) for r in np.unique(wide.index.get_level_values(0))],1) if role=='source_selection' else None
                    if ix is None:continue
                    if b.mean()==0:continue
                    boot=100*(1-a.to_numpy()[ix].mean((1,2))/b.to_numpy()[ix].mean((1,2)).clip(1e-24))
                    pairs.append(dict(role=role,metric=metric,arm=arm,reference=ref,files=len(wide),wins=int((a<b).sum()),
                       gain=100*(1-a.mean()/b.mean()),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    pd.DataFrame(pairs).to_csv(ROOT/'utility_pairs.csv',index=False)


@torch.inference_mode()
def run(arms,seeds):
    device()
    tr,va=preload('fit'),preload('source_selection')
    scalar,beta=fit_constants(tr)
    (ROOT/'utility_constants.json').write_text(json.dumps(dict(global_shrink=scalar,global_four=beta.tolist()),indent=2))
    nets={(a,seed):restore(a,seed) for a in arms for seed in seeds}
    raw,frame,alignment=[],[],[]
    for role,data in [('fit',tr),('source_selection',va)]:
        z,w,s,e,rows=data
        for i in range(0,len(z),4):
            ix=slice(i,i+4)
            zz,ww,ss,ee=[a[ix] for a in (z,w,s,e)]
            u,inv=dictionary(zz,ww)
            target=moments(ee,ww,u)
            a=dirs(zz,ww)
            native=a[:,2]+a[:,3]
            predictions={('strong',0):torch.zeros_like(ww),('wide',0):ww,('native',0):native,
                ('uniform',0):.5*(ww+native),('shrink',0):scalar*ww,('global4',0):ww+(a*beta[None,:,None,None,None,None]).sum(1),
                ('privileged_oracle',0):ww+solve(u,inv,target)}
            for key,net in nets.items():
                d,m=net(zz,ww,ss)
                predictions[key]=d
                if m is not None:
                    for n,r in enumerate(rows[ix]):
                        for k in range(4):
                            pred=m[n,...,k].flatten()
                            y=target[n,...,k].flatten()
                            alignment.append(dict(role=role,arm=key[0],seed=key[1],**r,direction=k,
                                         predicted2=pred.square().mean().item(),truth2=y.square().mean().item(),inner=(pred*y).mean().item(),
                                         mse=(pred-y).square().mean().item(),target_abs=y.abs().mean().item()))
            for (arm,seed),d in predictions.items():
                values=metrics(ee,d,ww)
                for n,r in enumerate(rows[ix]):
                    raw.append(dict(role=role,arm=arm,seed=seed,**r,**{k:v[n].item() for k,v in values.items()}))
                    if role=='source_selection':
                        ms=(ee[n]-d[n]).square().mean((0,2,3))
                        frame.extend(dict(role=role,arm=arm,seed=seed,**r,frame=t+1,mse=y) for t,y in enumerate(ms.tolist()))
    pd.DataFrame(raw).to_csv(ROOT/'utility_windows.csv.gz',index=False)
    pd.DataFrame(frame).to_csv(ROOT/'utility_frames.csv.gz',index=False)
    pd.DataFrame(alignment).to_csv(ROOT/'utility_alignment.csv.gz',index=False)
    summarize()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='*',default=['utility','mixmse','direct'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args();run(a.arms,a.seeds)
