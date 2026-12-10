"""Assess the already trained 20-frame models and published references on exact file pairs."""
import argparse
import time
import json

import numpy as np
import pandas as pd
import torch

from evidence import HERE,REVERSE,VALID,DEVELOPMENT,pack,Support,device,identity
from support_operator import ARMS,MemoryRepair
from issue_support import SupportIssue
from train_support import take
from physical_metrics import rows as physical
from state_data import file_hash,digest

OLD=HERE.parent/'spatial_evaluation'
METRICS=['mse','mean_field','dynamic','lag1','lag4','fluctuation','target_fluctuation','fluct_corr','energy','dot']

def read(arm,seed,steps):
    stem=f'{arm}_{seed}_{steps}'
    pc=HERE/(stem+'.pt')
    rec=json.loads((HERE/(stem+'_identity.json')).read_text())
    ck=torch.load(pc,map_location='cpu')
    assert rec['checkpoint']==file_hash(pc)
    assert (ck['arm'],ck['seed'],ck['budget'])==(arm,seed,steps)
    net=MemoryRepair(arm).cuda().eval().requires_grad_(False)
    net.load_state_dict(ck['weights'])
    return net

@torch.no_grad()
def score(roles,seed,budget):
    device()
    models={a:read(a,seed,budget) for a in ARMS}
    total=[]
    receipts=[]
    for r in roles:
        data,meta=pack(r)
        for i in range(0,len(meta),6):
            sl=slice(i,i+6)
            inp,y=take(data,sl)
            rec=[dict(m,role=r) for m in meta[sl]]
            h=inp[2]
            z=inp[1]
            for a,net in models.items():
                forecast=net(*inp)
                total+=physical(rec,a,forecast,y,h)
            total+=physical(rec,'shared_mispair_at_issue',models['shared'](*inp,intervention='mispair'),y,h)
            total+=physical(rec,'shared_pool_at_issue',models['shared'](*inp,intervention='pool'),y,h)
            for tag,p in [('base_history',h),('own_fforma6',z[:,:,0]),('own_empirical',z[:,:,1])]:
                total+=physical(rec,tag,p,y,h)
            for q,x,y0 in zip(rec,inp[0],y):
                receipts.append(dict(q,x_sha=digest(x),y_sha=digest(y0)))
        print(r,len(meta),flush=True)
    tab=pd.DataFrame(total)
    tab.to_csv(HERE/'physical_leads.csv.gz',index=False)
    pd.DataFrame(receipts).to_csv(HERE/'scored_windows.csv.gz',index=False)
    assert tab.groupby(['role','domain','file','rate','arm','origin',*(['member'] if 'member' in tab else [])],dropna=False).lead.nunique().eq(20).all()
    keys=['role','domain','file','arm']
    f=tab.groupby(keys)[METRICS].mean()
    for col,sel in [('first',tab.lead.eq(1)),('early5',tab.lead.le(5)),('late5',tab.lead.ge(16))]:
        f[col]=tab[sel].groupby(keys).mse.mean()
    f.groupby(level=['role','domain','arm']).mean().to_csv(HERE/'domains.csv')
    f.to_csv(HERE/'files.csv.gz')
    compare(tab,f,pd.DataFrame(receipts))
    audit()

def compare(tab,files,receipts):
    ids=['role','domain','file','origin','rate']
    cols=ids+['x_sha','y_sha']
    for role in tab.role.unique():
        prev=pd.read_csv(OLD/f'{role}_base1200_identity.csv.gz')
        now=receipts[receipts.role.eq(role)].copy()
        if 'member' in now:
            join=ids+['member']
            now=now.fillna({'member':0})
            prev=prev.fillna({'member':0})
        else:
            join=ids
        assert not prev.duplicated(join).any()
        same=now.merge(prev[join+['x_sha','y_sha']],on=join,validate='one_to_one',suffixes=('_now','_prior'))
        assert len(same)==len(now)
        assert same.x_sha_now.eq(same.x_sha_prior).all() and same.y_sha_now.eq(same.y_sha_prior).all()
    older=pd.read_csv(OLD/'file_scores_base1200.csv.gz')
    old_models=['native','simple','simple_refit','strong_direct','fforma6','history_affine','last','mean',
                'spatial_history_42','spatial_signed_42','plain_no_update','direct_seven','ridge','logit','linear']
    older=older[older.arm.isin(old_models)]
    results=[]
    with_refs=[]
    for (r,d),p in files.reset_index().groupby(['role','domain']):
        xt=p.pivot(index='file',columns='arm',values=['mse','first','early5','late5','mean_field','dynamic','lag1','lag4'])
        for scope in ('registered','content_sensitivity'):
            old=older[(older.role==r)&(older.domain==d)&(older.scope==scope)]
            if old.empty:
                continue
            y=old.pivot(index='file',columns='arm',values=['mse','first','early5','late5','mean_field','dynamic','lag1','lag4'])
            assert set(y.index)<=set(xt.index)
            joined=xt.loc[y.index].join(y)
            for metric in joined.columns.get_level_values(0).unique():
                q=joined[metric]
                l=q.shared.to_numpy()
                rng=np.random.default_rng(820)
                it=rng.integers(0,len(q),(4000,len(q)))
                for reference in q:
                    rr=q[reference].to_numpy()
                    d0=100*(1-l[it].mean(1)/rr[it].mean(1)) if len(q)>1 else np.array([np.nan])
                    lo,hi=np.quantile(d0,[.025,.975])
                    results.append(dict(role=r,domain=d,scope=scope,measure=metric,ref=reference,
                                        files=len(q),candidate=l.mean(),reference=rr.mean(),gain=100*(1-l.mean()/rr.mean()),lo=lo,hi=hi,wins=int((l<rr).sum())))
    pd.DataFrame(results).to_csv(HERE/'comparisons.csv.gz',index=False)

@torch.no_grad()
def audit():
    data,_=pack('source_selection')
    x,y=take(data,slice(0,1))
    o,z,h,keys,val,mag=x
    current=Support()
    perturb=o.clone()
    perturb[:,:,12:]+=0.012
    q,s,a=current(perturb)
    assert torch.equal(q[:,:8],keys[:,:8]) and torch.equal(s[:,:8],val[:,:8])
    # Perturb only the four measurements used as the first held suffix.
    perturb=o.clone();perturb[:,:,8:12]+=0.015
    q,s,a=current(perturb)
    assert torch.equal(q[:,:8],keys[:,:8]) and not torch.equal(s[:,:8],val[:,:8])
    elapsed=[]
    for arm in ('shared','pool','history'):
        net=SupportIssue(arm)
        replay=net.from_fields(o,z)
        expected=net.n(*x)
        assert torch.allclose(replay,expected,atol=2e-6,rtol=2e-4)
        if arm=='history':
            altered=z.clone();altered[:,:,4:]+=0.17
            assert torch.equal(replay,net.from_fields(o,altered))
        times=[]
        for _ in range(4):
            torch.cuda.synchronize()
            st=time.perf_counter()
            issued=net(o)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-st)*1000)
        assert torch.allclose(issued,replay,rtol=3e-3,atol=3e-5)
        elapsed.append(dict(arm=arm,max_cache_difference=float((replay-issued).abs().max()),
                            batch=1,median_ms=np.median(times),denoises=0 if arm=='history' else 4,
                            history_sha=digest(o),device=torch.cuda.get_device_name()))
    pd.DataFrame(elapsed).to_csv(HERE/'issue_audit.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--roles',nargs='+',choices=VALID+DEVELOPMENT,default=VALID+DEVELOPMENT)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--budget',type=int,default=900)
    a=p.parse_args()
    score(a.roles,a.seed,a.budget)
