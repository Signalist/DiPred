"""Issued source forecasts and cross-fit labels. All test sources are explicitly allowlisted."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent;REV=SCOPE/'reverse_observer'
for p in (REV,SCOPE,SCOPE.parent):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from issued import bundle
from issue_reverse import read
from train_repair import load_reverse
from observer_field import prepared,output
from fit_state import device

FIT=('fit','sim_fit','train')
VAL=('source_selection','sim_validation','valid')
DEV=('well_confirmation','well_replication','convection','seoul')
PAIRS=('band','matched_A','reverse_replace','reverse_refit')
def square(z):
    return z.square().flatten(1).mean(1)
def score(x,z,rev,signed,hist):
    f,p,b=prepared(x,z,rev,'signed')
    main=output(signed,f,p,b)
    return main,f
def projection(a,b):
    return (a*b).flatten(1).mean(1)/(square(a)*square(b)).clamp_min(1e-30).sqrt()

def observed_features(x):
    var=square(x-x.mean(2,True)).clamp_min(1e-11)
    dx=x[:,:,1:]-x[:,:,:-1]
    four=x[:,:,4:]-x[:,:,:-4]
    last=x[:,:,-1:]
    obs=[var.log(),(square(dx)/var).clamp_min(1e-12).log(),
         (square(four)/var).clamp_min(1e-12).log(),(square(last-x.mean(2,True))/var).clamp_min(1e-12).log(),
         projection(dx[:,:,1:],dx[:,:,:-1]),projection(four[:,:,4:],four[:,:,:-4]),
         (square(dx[:,:,-4:])/square(dx).clamp_min(1e-12)).clamp_min(1e-12).log()]
    return var,obs

def direction_features(x,d,h,en,var):
    last=x[:,:,-1:]
    return [(en/var).clamp_min(1e-12).log(),projection(d,h-last),projection(d,(x[:,:,-4:]-x[:,:,-8:-4]).mean(2,True).expand_as(d)),
                (square(d[:,:,:5])/en.clamp_min(1e-12)).clamp_min(1e-12).log(),(square(d[:,:,-5:])/en.clamp_min(1e-12)).clamp_min(1e-12).log()]

def extract(x,z,y,rev,signed,hist):
    var,obs=observed_features(x)
    znull=z[:,:,[0,1,2,3,3,2,1]]
    fh,ph,b=prepared(x,znull,rev,'signed')
    cancel=output(signed,fh,ph,b);trained=output(hist,fh,ph,b)
    out=[]
    for sign in (1,-1):
        q=z.clone() if sign==-1 else z
        if sign==-1:
            for i,j in ((4,3),(5,2),(6,1)):q[:,:,i]=2*z[:,:,j]-z[:,:,i]
        full,ctx=score(x,q,rev,signed,hist)
        centers=[q[:,:,2],q[:,:,3],cancel,trained]
        issues=[q[:,:,5],q[:,:,4],full,full]
        stat=ctx.flatten(1,3)
        # Per-coordinate mean and across-block variation, without domain or absolute coordinates.
        feat=torch.cat([stat.mean(1),stat.std(1,unbiased=False)],-1)
        for pair,h,n in zip(PAIRS,centers,issues):
            d=n-h;er=y-h;en=square(d)
            align=(d*er).flatten(1).mean(1);u=2*align-en
            hcost=square(er);ncost=square(n-y)
            assert torch.allclose(u,hcost-ncost,rtol=5e-3,atol=1e-6)
            hdy=square(er-er.mean(2,True));ny=n-y;ndy=square(ny-ny.mean(2,True))
            dv=direction_features(x,d,h,en,var)
            vs=torch.stack([*obs,*dv,var,en,align,u,hcost,ncost,hdy,ndy],1)
            out.append((pair,sign,torch.cat([vs,feat],1).cpu().numpy()))
    return out

@torch.no_grad()
def run():
    device();torch.set_num_threads(2)
    rev=load_reverse('expanded');s=read('expanded','signed',42);h=read('expanded','history',42)
    cols=[f'ac{i}' for i in range(7)]+[f'd{i}' for i in range(5)]+['var','en','align','u','hmse','nmse','hdyn','ndyn']+[f'ctx{i}' for i in range(122)]
    lock={}
    for role in FIT+VAL+DEV:
        pack=bundle(role);x,z,y=pack['data'];records=[]
        for i in range(0,len(x),4):
            sl=slice(i,i+4);case=pd.DataFrame(pack['rows'][sl]).assign(role=role)
            for pair,sign,a in extract(x[sl].cuda(),z[sl].cuda(),y[sl].cuda(),rev,s,h):
                records.append(pd.concat([case.assign(pair=pair,sign=sign).reset_index(drop=True),pd.DataFrame(a,columns=cols)],axis=1))
        pd.concat(records).to_pickle(HERE/(role+'_observables.pkl.gz'),compression='gzip')
        lock[role]=hashlib.sha256((REV/(role+'_identity.json')).read_bytes()).hexdigest()
        print(role,len(x),flush=True)
    (HERE/'source_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
if __name__=='__main__':run()
