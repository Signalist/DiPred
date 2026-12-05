"""Matched point-training on fit files; three complete source conditions for selection."""
import argparse
import csv
import json
import time
import numpy as np
import pandas as pd
import torch
from issue_basis import ROOT,UNIT,cache
from fit_state import device
from utility_net import UtilityNet,dirs,dictionary,moments,solve,tiles


def preload(role):
    d,p=cache(role)
    return tuple(v.cuda() for v in (d['z'],p['wide'],p['scale'],d['e']))+(d['rows'],)


def equal(rows):
    df=pd.DataFrame(rows)
    count=df.groupby('file').file.transform('size')
    conditions=df.groupby('re').file.transform('nunique')
    p=1/(count*conditions)
    return (p/p.sum()).values


def score(e,d):
    return (e-d).square().flatten(1).mean(1)


@torch.no_grad()
def validation(net,data):
    z,w,s,e,rows=data
    d=torch.cat([net(z[i:i+6],w[i:i+6],s[i:i+6])[0] for i in range(0,len(e),6)])
    df=pd.DataFrame(rows).assign(loss=score(e,d).tolist(),base=score(e,w).tolist())
    group=df.groupby(['re','file'])[['loss','base']].mean().groupby('re').mean()
    r=group.loss/group.base
    return .5*(r.mean()+r.max()),r.tolist(),group.loss.mean()


def step(net,opt,z,w,s,e):
    d,m=net(z,w,s)
    if net.arm=='utility':
        u,_=dictionary(z,w)
        truth=moments(e,w,u)
        loss=(m-truth).square().mean()
    else:
        loss=score(e,d).mean()/UNIT**2
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
    if not torch.isfinite(grad):raise ValueError('nonfinite gradient')
    info=[loss.item(),score(e,d).mean().item(),grad.item(),net.input.weight.grad.norm().item()]
    opt.step()
    return info


def e0(tr):
    z,w,s,e=(x[:2] for x in tr[:4])
    u,inv=dictionary(z,w)
    m=moments(e,w,u)
    delta=solve(u,inv,m)
    identity=(score(e,w)-score(e,w+delta)-((2*(e-w)*delta-delta.square()).flatten(1).mean(1))).abs().amax().item()
    assert identity<1e-9 and (score(e,w+delta)<=score(e,w)).all()
    target_win=tiles(e[:,None]).squeeze(-2)
    from utility_net import whole
    assert torch.equal(e,whole(target_win))
    logs={}
    for a in ['utility','mixmse','direct']:
        torch.manual_seed(42)
        net=UtilityNet(a).cuda()
        assert torch.equal(net(z,w,s)[0],w)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        v=[step(net,opt,z,w,s,e) for _ in range(51)]
        assert v[1][-1]>0 and v[-1][0]<v[0][0]
        logs[a]=v
    (ROOT/'utility_e0.json').write_text(json.dumps(dict(identity_max=identity,real_tiny=logs,
       columns=['objective','physical_mse','gradient','input_gradient']),indent=2))


def train(arm,seed,steps,tr,va):
    z,w,s,e,rows=tr
    opt_lr=.0005
    torch.manual_seed(seed)
    net=UtilityNet(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=opt_lr,weight_decay=.0001)
    idx=np.random.default_rng(seed).choice(len(z),(steps,4),p=equal(rows))
    base=f'utility_{arm}_{seed}'
    start=time.perf_counter()
    best=float('inf')
    with (ROOT/f'{base}_curve.csv').open('w',newline='') as f:
        log=csv.writer(f);log.writerow(['step','seconds','lr','train_loss','train_mse','gradient','encoder_gradient','selection','low_ratio','middle_ratio','high_ratio','source_mse'])
        for i in range(steps+1):
            val=['']*5
            if i%150==0 or i==steps:
                key,risk,mse=validation(net,va)
                val=[key,*risk,mse]
                if key<best:
                    best=key
                    torch.save(dict(weights=net.state_dict(),selected=i,score=key,seed=seed,arm=arm),ROOT/f'{base}_best.pt')
                print(arm,seed,i,'selection',round(key,6),'mse',round(1e6*mse,3),flush=True)
            row=['']*4
            lr=opt_lr if i<900 else .25*opt_lr
            if i<steps:
                ix=idx[i]
                opt.param_groups[0]['lr']=lr
                row=step(net,opt,z[ix],w[ix],s[ix],e[ix])
            log.writerow([i,time.perf_counter()-start,lr,*row,*val])
            if i%150==0:f.flush()
    torch.save(dict(weights=net.state_dict(),step=steps,seed=seed,arm=arm),ROOT/f'{base}_last.pt')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--arms',nargs='+',default=['utility','mixmse','direct'])
    a.add_argument('--seeds',nargs='+',type=int,default=[42])
    a.add_argument('--steps',type=int,default=1800)
    a.add_argument('--e0',action='store_true')
    args=a.parse_args()
    device()
    tr,va=preload('fit'),preload('source_selection')
    if args.e0:e0(tr)
    for arm in args.arms:
        for seed in args.seeds:train(arm,seed,args.steps,tr,va)
