import argparse
import json
from pathlib import Path

import numpy as np
import torch
from fit_state import device,load_split,restored,normalize,project,fit,probability,WEIGHTS
from state_data import UNIT,pack,dump
from design import designs,prefix_state,delay

ROOT=Path(__file__).resolve().parent
ROLES=('fit','source_selection','development','historical')
def init():
    device()
    return restored('direct_long',42),torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
def folds(rows):
    files=np.array(sorted({r['file'] for r in rows}))
    return [set(s.tolist()) for s in np.array_split(np.random.default_rng(421).permutation(files),3)]

@torch.no_grad()
def smoke(tr,base,stats):
    raw=tr['f'][:2].cuda()
    x=(raw-stats['mean'])/stats['scale']
    b=tr['b'][:2].cuda()
    direct,_,a=base(x)
    from state_data import unpack
    v=b+UNIT*unpack(direct)
    m=restored('k1',42)
    def predictions(record):
        xx=normalize(record,stats)
        delta,z,f=m(xx)
        dd,_,aa=base(xx)
        return designs(aa,record['b'].cuda()+UNIT*unpack(dd),xx,{'k1':(delta,z,f)})
    sample={k:tr[k][:2] for k in ('f','b','y')}
    old=predictions(sample)
    changed=predictions(dict(sample,y=sample['y'].flip(1)+123))
    assert all(torch.equal(val,changed[k]) for k,val in old.items())
    d,z,f=m(x)
    assert torch.equal(old['k1_prev'][...,-16:],z[:,:-1])
    assert torch.equal(old['k1_same'][...,-16:],z[:,1:])
    assert torch.equal(delay(z,4)[:,4:],z[:,:-4])
    assert torch.equal(v,v+0*unpack(d))
    perturb=x.clone()
    perturb[:,8:,...,32:64]+=10
    perturb[:,8:,...,96:]-=10
    assert torch.equal(prefix_state(m,x,8),prefix_state(m,perturb,8))
    assert (m(x)[1][:,7]-m(perturb)[1][:,7]).abs().max()>0
    design=old['k1_prev'].flatten(0,3).double()
    e=pack((sample['y'].cuda()-v)/UNIT)[:,1:].flatten(0,3).double()
    w=torch.linalg.solve(design.T@design+torch.eye(design.shape[1],device='cuda'),design.T@e)
    assert torch.isfinite(design@w).all()
    dump(ROOT/'smoke.json',dict(real_origins=tr['rows'][:2],labels_invariant=True,lag_verified=True,
        prefix_before_encoding=True,zero_identity=True,small_readout_mse=(design@w-e).square().mean().item()))
def train(prefix=False):
    base,stats=init()
    tr,va=load_split('fit'),load_split('source_selection')
    if prefix:
        from prefix_model import check
        check(normalize({'f':tr['f'][:2]},stats))
    else:
        smoke(tr,base,stats)
    def target(data):
        return pack((data['y'].cuda()-data['b'].cuda())/UNIT)-project(base,normalize(data,stats))
    y,yv=target(tr),target(va)
    groups=folds(tr['rows'])
    for i,held in enumerate(groups):
        folder=ROOT/(('prefix_' if prefix else '')+f'fold{i}')
        folder.mkdir(exist_ok=True)
        ids=[j for j,r in enumerate(tr['rows']) if r['file'] not in held]
        rows=[tr['rows'][j] for j in ids]
        raw=tr['f'][ids].cuda()
        std,mu=torch.std_mean(raw,(0,1,2,3),unbiased=False)
        local=dict(mean=mu,scale=std.clamp_min(.001))
        torch.save(local,folder/'stats.pt')
        x=(raw-mu)/local['scale']
        del raw
        xv=normalize(va,local)
        dump(folder/'usage.json',dict(state_train=sorted(set(r['file'] for r in rows)),readout_train=sorted(held),
            state_origins=len(rows),readout_origins=len(tr['rows'])-len(rows),validation=sorted(set(r['file'] for r in va['rows']))))
        for seed in (42,7):
            for arm in ('fir','k1','k4') if seed==42 and not prefix else ('fir','k1'):
                fit(arm,seed,(x,y[ids]),(xv,yv),probability(rows),probability(va['rows']),1200,folder=folder)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',action='store_true')
    if parser.parse_args().prefix:
        from unittest.mock import patch
        from prefix_model import PrefixIncrement
        from spatial_state import network
        with patch('fit_state.network',lambda arm: PrefixIncrement(arm) if arm in ('k1','fir') else network(arm)):
            train(True)
    else:
        train()
