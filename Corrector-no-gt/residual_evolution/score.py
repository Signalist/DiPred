"""All predictions are released before targets are opened. Statistics retain trajectory identifiers."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from flow import Native, fields
from spatial_subspace.common import Background, batches
from .core import OUT, head
from .position import Policy


def window_stats(pred, target, last_pred, last_true):
    axes=(1,2,3,4)
    err=pred-target
    p=pred-pred.mean(2,keepdim=True)
    y=target-target.mean(2,keepdim=True)
    pe,ye=p.square().mean(axes),y.square().mean(axes)
    jump=(pred[:,:,0]-last_pred)-(target[:,:,0]-last_true)
    def mass(z):
        e=z.square().mean((1,2))
        e=torch.nn.functional.avg_pool2d(e,4).flatten(1)
        return e/e.sum(1,keepdim=True).clamp_min(1e-24)
    def lag(z):
        a,b=z[:,:,1:],z[:,:,:-1]
        return (a*b).mean(axes)/(a.square().mean(axes)*b.square().mean(axes)).sqrt().clamp_min(1e-24)
    return dict(mse=err.square().mean(axes), mean_error=err.mean(2).square().mean((1,2,3)),
                fluct_error=(p-y).square().mean(axes),pred_energy=pe,true_energy=ye,
                phase=(p*y).mean(axes)/(pe*ye).sqrt().clamp_min(1e-24),
                loc_tv=(mass(p)-mass(y)).abs().sum(1)*.5,jump_mse=jump.square().mean((1,2,3)),
                lag1_pred=lag(p),lag1_true=lag(y),increment_mse=(p.diff(dim=2)-y.diff(dim=2)).square().mean(axes))


def create(name,seed,bg):
    if name in ('native','analogsplit','analogdiagonal'):
        def policy(x,h,b,t,mu,c):
            if name=='native':return torch.zeros_like(b)
            if name=='analogsplit':return c
            return bg.correction(x,h,b,t,mu,True)
        return policy
    if name in ('half','rank2','matched','C','D','E'):
        return head(name,seed)
    if name.startswith('direction_'):
        from .intervention import Intervention
        return Intervention(name[10:],seed)
    if name.startswith('ar_'):
        from .recurrence import Recurrence
        return Recurrence.load(name[3:])
    if name.startswith('prop_'):
        from .propagate import Model
        return Model.load(name[5:],seed)
    return Policy(name,seed)


def release(native,bg,policy,x,mu,horizon):
    if hasattr(policy,'initialize'):policy.initialize(x,mu,horizon)
    h=x
    for t in range(0,horizon,20):
        b=native(h)
        c=bg.correction(x,h,b,t,mu)
        adj=policy(x,h,b,t,mu,c)
        h=(b+adj).contiguous()
        yield h


@torch.no_grad()
def run(name,seed,native,bg):
    policy=create(name,seed,bg)
    frame_rows,win_rows=[],[]
    for start,horizon in [(400,440),(40,800)]:
        for rows,x in batches('development',[start],horizon):
            mu=bg.memory(x)
            preds=list(release(native,bg,policy,x,mu,horizon))
            y=fields(rows,20,horizon)
            last_pred=last_true=x[:,:,-1]
            for j,p in enumerate(preds):
                t=j*20
                target=y[:,:,t:t+20]
                vals=window_stats(p,target,last_pred,last_true)
                last_pred,last_true=p[:,:,-1],target[:,:,-1]
                vmat=torch.stack(list(vals.values()),1).cpu().numpy()
                ferr=(p-target).square().mean((-1,-2)).cpu().numpy()
                for i,r in enumerate(rows):
                    key=(r['file'],r['group'],r['start'],name,seed)
                    win_rows.append((*key,t+1,*vmat[i]))
                    for lead in range(20):
                        frame_rows.append((*key,t+1+lead,*ferr[i,:,lead]))
    keys=['file','group','start','method','seed']
    pd.DataFrame(win_rows,columns=keys+['first']+list(vals)).to_csv(OUT/f'windows_{name}_{seed}.csv.gz',index=False)
    pd.DataFrame(frame_rows,columns=keys+['lead','u_mse','v_mse']).to_csv(OUT/f'frames_{name}_{seed}.csv.gz',index=False)
    print(name,seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--names',nargs='+',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42])
    args=p.parse_args()
    native,bg=Native(),Background()
    for seed in args.seeds:
        for name in args.names:run(name,seed,native,bg)
