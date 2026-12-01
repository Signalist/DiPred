"""Can a withheld tail of the initial observation distinguish a useful reference before deployment?"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from reliability.backbone import configure
from .data import CACHE,OUT,SEEDS,cases,read,save
from .references import Native,Reference
from .forks import source,weights
from .policy import risk_features
from .rollout import Runner
ARMS=('native','reference','smooth','pod_compact_ordered')
BASE=('support','log_speed','prefix_misfit','spread','rate')
STATE=('level','motion','radius','angle','boundary')
HIND=tuple(f'{f}_{k}' for k in (5,10) for f in ('native_error','reference_error','persistence_error','relative_expert_error','relative_increment_error'))
SETTINGS=('constant','support','initial','disagreement','hindcast')
def inputs(x,ref,station,net,sc):
    b=net(x,sc);r=ref['R'][:,:,:20]
    v=risk_features(ref,x,b,r,0)
    feats=[ref['support'],ref['unit'].log(),ref['misfit'],ref['spread'],ref['rate'],*v[:,:5].unbind(1)]
    u=ref['unit']
    for k in (5,10):
        # No unseen field is consumed: the padding repeats the earliest observable value.
        h=torch.cat([x[:,:,:1].expand(-1,-1,k,-1,-1),x[:,:,:20-k]],2)
        target=x[:,:,20-k:]
        bb=net(h,sc)[:,:,:k]
        rr=station.build(h,20)['R'][:,:,:k]
        def loss(e):
            return e.square().mean((1,2,3,4))/u.square()
        e1=loss(bb-target);e2=loss(rr-target);e0=loss(h[:,:,-1:]-target)
        def ratio(a,b):
            return (a-b)/(a+b).clamp_min(1.e-8)
        db=bb.diff(dim=2)-target.diff(dim=2);dr=rr.diff(dim=2)-target.diff(dim=2)
        feats.extend([torch.log1p(1000*e1),torch.log1p(1000*e2),torch.log1p(1000*e0),ratio(e1,e2),ratio(loss(db),loss(dr))])
    return torch.stack(feats,1)

@torch.inference_mode()
def measure(rows,loader,seed,exclude=False,H=200):
    run=Runner('station','station',seed);saved=[]
    for i in range(0,len(rows),8):
        part=rows[i:i+8];x=loader(part,0,20)
        names=[r['file'] for r in part] if exclude else None
        ref=run.ref.build(x,H,names);sc=run.native.scale(x)
        # A fit query must exclude its own source trajectory in both the full and withheld-prefix matches.
        class WithExclusions:
            def build(self,h,count):return run.ref.build(h,count,names)
        z=inputs(x,ref,WithExclusions(),run.native,sc)
        truth=loader(part,20,H);errs=[]
        for t,v,_,_ in run.windows(x,H,ARMS,names,ref):
            errs.append(torch.stack([(v[a]-truth[:,:,t:t+20]).square().mean((1,2,3,4)) for a in ARMS],1))
        e=torch.stack(errs,2).cpu().numpy()
        saved.append(dict(x=z.cpu().numpy(),errors=e,unit=ref['unit'].cpu().numpy(),re=[r['re'] for r in part],
                          files=[r['file'] for r in part],start=[r['start'] for r in part]))
    return {k:np.concatenate([a[k] for a in saved]) for k in saved[0]}

def source_data(role,seed):
    allrows=[]
    for d in ('station','forced','airfoil'):
        p=CACHE/f'hindcast_{d}_{role}_{seed}.npz'
        if not p.exists():
            rows,H,reader,_=source(d,role)
            val=measure(rows,reader,seed,exclude=(d=='station' and role=='fit'))
            np.savez_compressed(p,**val)
        a=dict(np.load(p));a['domain']=np.array([d]*len(a['re']));allrows.append(a)
    return {k:np.concatenate([r[k] for r in allrows]) for k in allrows[0]}

def labels(a):
    e=a['errors']
    return .5*(e[:,:,:10].mean(2)+e[:,:,8:10].mean(2))
def fit(d,method,alpha):
    n={'initial':len(BASE),'disagreement':len(BASE+STATE),'hindcast':len(BASE+STATE+HIND),'constant':0}[method]
    risk=labels(d)
    relative=(risk-risk[:,2:3])/risk.mean(1,keepdims=True).clip(1.e-12)
    w=np.zeros(len(risk))
    for dom in np.unique(d['domain']):
        take=d['domain']==dom
        w[take]=weights(d['re'][take])/take.sum()
    w=w/w.mean()
    z=d['x'][:,:n].astype('f8')
    mu=np.average(z,weights=w,axis=0);sd=np.average((z-mu)**2,weights=w,axis=0)**.5
    sd=sd.clip(1.e-5)
    X=np.column_stack([np.ones(len(z)),((z-mu)/sd).clip(-4,4)])
    beta=np.linalg.solve(X.T@(w[:,None]*X)+np.diag([.001]+[alpha]*n)*len(X),X.T@(w[:,None]*relative))
    return dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist())
def choose(d,m,method):
    if method=='support':return np.where(d['x'][:,0]>=.5,2,0)
    z=d['x'][:,:len(m['mu'])]
    X=np.column_stack([np.ones(len(z)),((z-m['mu'])/m['sd']).clip(-4,4)])
    return (X@np.array(m['beta'])).argmin(1)
def score(d,choice):
    cost=labels(d);idx=np.arange(len(cost));ex=cost[idx,choice]
    rows=dict(re=d['re'],file=d['files'],domain=d['domain'],start=d['start'],choice=[ARMS[i] for i in choice],
              loss=ex,relative=(ex-cost.min(1))/cost.mean(1).clip(1e-12),oracle=cost.min(1))
    for i,a in enumerate(ARMS):rows[a]=cost[:,i]
    return pd.DataFrame(rows)
def groups(d):
    return np.array([f'{k}_{r}' for k,r in zip(d['domain'],d['re'])])
def subset(d,i):
    return {k:v[i] for k,v in d.items()}
def train(seed):
    tr=source_data('fit',seed);dev=source_data('dev',seed)
    results=[];models={}
    for method in SETTINGS:
        if method=='support':m={};alpha=0.
        else:
            opts=[]
            for alpha in (.1,1.,10.):
                m=fit(tr,method,alpha);rows=score(dev,choose(dev,m,method))
                criterion=rows.groupby(['domain','re']).relative.mean().groupby(level=0).mean().mean()
                opts.append((criterion,alpha,m))
            _,alpha,m=min(opts,key=lambda x:x[0])
        models[method]=m
        results.append(score(dev,choose(dev,m,method)).assign(split='development',method=method))
        # Cross-fit the selector; predictor and reference are fixed source estimators.
        order=groups(tr);selection=np.zeros(len(order),int)
        for group in np.array_split(np.unique(order),5):
            i=np.isin(order,group);oof={} if method=='support' else fit(subset(tr,~i),method,alpha)
            selection[i]=choose(subset(tr,i),oof,method)
        results.append(score(tr,selection).assign(split='crossfit',method=method))
        for domain in np.unique(dev['domain']):
            keep=tr['domain']!=domain;held=dev['domain']==domain
            loo={} if method=='support' else fit(subset(tr,keep),method,alpha)
            results.append(score(subset(dev,held),choose(subset(dev,held),loo,method)).assign(split='held_domain',method=method))
    table=pd.concat(results,ignore_index=True)
    table.to_csv(OUT/f'hindcast_source_{seed}.csv.gz',index=False)
    save(OUT/f'hindcast_model_{seed}.json',dict(features=BASE+STATE+HIND,arms=ARMS,models=models))
    print(seed,table.query("split=='development'").groupby(['method','domain','re']).relative.mean().groupby(level=[0,1]).mean().round(3).to_dict(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a=p.parse_args();configure()
    for seed in a.seeds:train(seed)
