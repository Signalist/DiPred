"""Matched neural readouts fitted only on the two source training cohorts."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from local_credit_model import HERE,Coeff,LIB,file_hash
from prepare_credit import ROLES,CACHE
from fit_state import device
from train_controls import weights

def dataset(role):
    identity=json.loads((HERE/f'{role}_cache.json').read_text())
    path=CACHE/identity['cache_name']/'moments.pt'
    d=torch.load(path,map_location='cpu')
    assert d['identity']==identity['identity']
    return d

def setup(d,ix):
    f,g,a,e=d['tensors']
    f=f[:,:,ix].cuda();g=g[:,:,ix,:][:,:,:,ix].cuda();a=a[:,:,ix].cuda();e=e.cuda()
    df=pd.DataFrame(d['meta']);df['risk']=e.mean(1).cpu().numpy();ref=df.groupby(['domain','file']).risk.mean().groupby('domain').mean()
    unit=torch.as_tensor(df.domain.map(ref).to_numpy(),device='cuda')
    w=weights(d['meta'])
    return dict(f=f,g=g,a=a,e=e,unit=unit,prob=w,w=torch.as_tensor(w,device='cuda'),rows=d['meta'])

def loss(net,d,ix):
    c=net(d['f'][ix]);g=d['g'][ix];a=d['a'][ix]
    dot=(a*c).sum(-1);en=(c[...,None,:]@g@c[...,None]).squeeze(-1).squeeze(-1)
    err=d['e'][ix]-2*dot+en
    return err.mean(1),dot.mean(),en.mean()

@torch.inference_mode()
def score(net,d):
    err=[]
    for i in range(0,len(d['rows']),36):
        y,*_=loss(net,d,slice(i,i+36));err.append(y)
    e=torch.cat(err);return float((d['w']*e/d['unit']).sum()),float((d['w']*e).sum())

def train(kind,ds,modes,seeds,steps):
    data={k:setup(v,LIB[kind]) for k,v in ds.items()}
    for mode in modes:
        for seed in seeds:
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            net=Coeff(mode).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015)
            tag=f'{kind}_{mode}_{seed}';start=time.perf_counter();best=np.inf;rows=[]
            for step in range(steps+1):
                row=dict(step=step)
                if step%150==0 or step==steps:
                    scores=np.array([score(net,data[r]) for r in ROLES[2:]])
                    criterion=np.log(scores[:,0]).mean()
                    row.update(validation=criterion,original=scores[0,1],numerical=scores[1,1],pooled_physical=scores[:,1].mean())
                    if criterion<best:
                        best=criterion
                        torch.save(dict(weights=net.state_dict(),selected=step,criterion=criterion,seed=seed,mode=mode,kind=kind,budget=steps,pooled=row['pooled_physical'],nparam=sum(p.numel() for p in net.parameters())),HERE/f'{tag}.pt')
                if step<steps:
                    risks=[];dots=[];ens=[]
                    for r in ROLES[:2]:
                        d=data[r];ix=rng.choice(len(d['rows']),6,p=d['prob'])
                        e,dot,en=loss(net,d,ix);risks.append((e/d['unit'][ix]).mean());dots.append(dot);ens.append(en)
                    val=torch.stack(risks).mean();opt.zero_grad();val.backward()
                    hidden=net.net[0].weight.grad.norm()
                    if step==0:assert float(torch.stack(ens).mean())==0
                    if step==1:assert float(hidden)>0
                    gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3)
                    opt.param_groups[0]['lr']=.0015 if step<steps*2/3 else .0004
                    opt.step();row.update(loss=float(val),dot=float(torch.stack(dots).mean()),energy=float(torch.stack(ens).mean()),gradient=float(gn),hidden_gradient=float(hidden))
                row['seconds']=time.perf_counter()-start;rows.append(row)
            pd.DataFrame(rows).to_csv(HERE/f'{tag}_curve.csv',index=False)
            print(tag,best,round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kinds',nargs='+',choices=LIB);a.add_argument('--modes',nargs='+',default=['signed'],choices=['signed','power','raw']);a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--steps',type=int,default=1200);o=a.parse_args()
    device();torch.set_num_threads(1);ds={r:dataset(r) for r in ROLES}
    for kind in o.kinds:train(kind,ds,o.modes,o.seeds,o.steps)
