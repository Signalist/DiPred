"""Paired source-only training and complete physical scoring."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from evidence import HERE,REVERSE,TRAIN,VALID,pack,device
from support_operator import ARMS,MemoryRepair
from fit_reverse import rates
from ordinary import makeunits
from physical_metrics import rows as physical_rows
from state_data import file_hash

def take(data,indices):
    x,z,y,k,s,m,h=[q[indices].cuda() for q in data]
    return (x,z,h,k,s,m),y

@torch.no_grad()
def assess(net,data,meta,roles=VALID,emit=False):
    records=[]
    for r in roles:
        for first in range(0,len(meta[r]),6):
            ix=slice(first,first+6)
            inputs,y=take(data[r],ix)
            hat=net(*inputs)
            if emit:
                records.extend(physical_rows([dict(ob,role=r) for ob in meta[r][ix]],net.arm,hat,y,inputs[2]))
                continue
            a=(hat-y).square()
            h=(inputs[2]-y).square()
            ff=(inputs[1][:,:,0]-y).square()
            v=torch.stack([q.flatten(1).mean(1) for q in (a,h,ff,a[:,:,:5],a[:,:,-5:])],1)
            for rec,t in zip(meta[r][ix],v.tolist()):
                records.append(dict(rec,role=r,**dict(zip(('mse','base','fforma6','first5','last5'),t))))
    tab=pd.DataFrame(records)
    if emit:
        return tab
    domains=tab.groupby(['role','domain','file'])[['mse','fforma6']].mean().groupby(level=[0,1]).mean()
    score=np.log((domains.mse/domains.fforma6).groupby('role').mean()).mean()
    return float(score),tab

def run(arms,seed,budget):
    device()
    data={};meta={}
    for role in TRAIN+VALID:
        data[role],meta[role]=pack(role)
    prob={r:rates(meta[r]) for r in TRAIN}
    weights={r:torch.tensor(pd.DataFrame(meta[r]).domain.map(makeunits(dict(data=data[r][:3],rows=meta[r]))).to_numpy(),device='cuda') for r in TRAIN}
    source_ids={r:file_hash(HERE/f'{r}_support.json') for r in data}

    for arm in arms:
        start=time.perf_counter()
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=MemoryRepair(arm).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0008)
        tag=f'{arm}_{seed}_{budget}'
        cp=HERE/(tag+'.pt')
        logs=[];best=np.inf
        for step in range(budget+1):
            row=dict(step=step)
            if step%150==0 or step==budget:
                score,tab=assess(net,data,meta)
                row['criterion']=score
                if step==0:
                    assert np.array_equal(tab.mse.to_numpy(),tab.base.to_numpy())
                if score<best:
                    best=score
                    torch.save(dict(arm=arm,seed=seed,budget=budget,step=step,weights=net.state_dict()),cp)
                    tab.to_csv(HERE/(tag+'_windows.csv.gz'),index=False)
            if step<budget:
                total=[];parts=[]
                for r in TRAIN:
                    idx=rng.choice(len(prob[r]),4,p=prob[r])
                    x,y=take(data[r],idx)
                    p,a,entropy,spread=net(*x,details=True)
                    err=(p-y).square()
                    total.append((err.flatten(1).mean(1)/weights[r][idx]).mean())
                    base=x[2]
                    parts.append(torch.stack([err.mean(),err[:,:,:1].mean(),err[:,:,:5].mean(),
                                               err[:,:,-5:].mean(),a.square().mean(),(a*(y-base)).mean(),
                                               entropy,spread]))
                objective=torch.stack(total).mean()
                opt.zero_grad()
                objective.backward()
                g=float(net.embed[0].weight.grad.norm())
                if step==1:
                    assert g>0,(arm,g)
                raw=float(nn.utils.clip_grad_norm_(net.parameters(),3))
                row.update(objective=float(objective),memory_grad=g,grad=raw)
                row.update(zip(('mse','first','first5','last5','delta_energy','alignment','attention_entropy','state_variance'),
                               torch.stack(parts).mean(0).tolist()))
                opt.param_groups[0]['lr']=.0008 if step<budget*2/3 else .0002
                opt.step()
            logs.append(row)
            if step%150==0 or step==budget:
                pd.DataFrame(logs).to_csv(HERE/(tag+'_curve.csv'),index=False)
                print(tag,step,row['criterion'],flush=True)
        ck=torch.load(cp,map_location='cpu')
        net.load_state_dict(ck['weights'])
        scores=assess(net,data,meta,emit=True)
        scores.to_csv(HERE/(tag+'_leads.csv.gz'),index=False)
        ids=dict(arm=arm,seed=seed,budget=budget,update=ck['step'],params=sum(p.numel() for p in net.parameters()),
                 code=file_hash(Path(__file__)),operator=file_hash(HERE/'support_operator.py'),sources=source_ids,
                 checkpoint=file_hash(cp),elapsed_seconds=time.perf_counter()-start,criterion=best)
        (HERE/(tag+'_identity.json')).write_text(json.dumps(ids,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=900)
    a=p.parse_args()
    run(a.arms,a.seed,a.steps)
