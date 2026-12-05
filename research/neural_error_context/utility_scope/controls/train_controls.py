"""Fit seven-way physical-MSE stacks on the predeclared source pairs."""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import torch
from seven_bank import HERE,CACHE,ROLES
from fit_state import device
from stack_heads import HEADS,transform,invert
from band_transfer import matrices

def data(role):
    m=json.loads((HERE/f'{role}_identity.json').read_text())
    return torch.load(CACHE/m['cache'],map_location='cpu')

def weights(rows):
    domains={r['domain'] for r in rows}
    files=Counter((r['domain'],r['file']) for r in rows)
    nfiles=Counter(d for d,f in files)
    a=np.array([1/(len(domains)*nfiles[r['domain']]*files[(r['domain'],r['file'])]) for r in rows])
    assert np.isclose(a.sum(),1)
    return a

def batches(ds,idx):
    return tuple(ds[k][idx].cuda() for k in ('x','bank','y'))

def solve_global(ds):
    gram=np.zeros((7,7))
    for role in ROLES[:2]:
        d=ds[role];w=weights(d['rows'])
        for i in range(0,len(w),8):
            idx=slice(i,i+8)
            e=(d['bank'][idx].cuda()-d['y'][idx].cuda().unsqueeze(2)).transpose(1,2).flatten(2)
            g=e@e.transpose(1,2)/e.shape[-1]
            gram+=(g.cpu().numpy()*w[idx,None,None]).sum(0)/2
    norm=gram/np.trace(gram)
    sol=minimize(lambda a:a@norm@a,np.full(7,1/7),jac=lambda a:2*norm@a,method='SLSQP',bounds=[(0.,1.)]*7,constraints=[dict(type='eq',fun=lambda a:a.sum()-1,jac=lambda a:np.ones(7))],options={'ftol':1e-14,'maxiter':500})
    assert sol.success,sol.message
    (HERE/'global_weights.json').write_text(json.dumps(dict(weights=sol.x.tolist(),error_gram=gram.tolist(),objective_physical=sol.x@gram@sol.x,solver=str(sol.message)),indent=2)+'\n')

def score(model,data):
    total=0.;out={}
    with torch.inference_mode():
        for role in ROLES[2:]:
            d=data[role];w=weights(d['rows'])
            loss=[]
            for i in range(0,len(w),8):
                x,b,y=batches(d,slice(i,i+8))
                loss.extend((model(x,b)-y).square().mean((1,2,3,4)).cpu().tolist())
            loss=np.asarray(loss)
            for domain in sorted({r['domain'] for r in d['rows']}):
                ix=np.array([r['domain']==domain for r in d['rows']])
                out[domain]=np.average(loss[ix],weights=w[ix])
            total+=.5*(loss*w).sum()
    return total,out

def fit(kind,seed,steps,ds):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=HEADS[kind]().cuda()
    leaf=net.net[-1] if kind=='activity' else net.logits[-1]
    torch.nn.init.zeros_(leaf.weight);torch.nn.init.zeros_(leaf.bias)
    x,b,y=batches(ds['source_selection'],slice(0,2))
    worst=(net(x,b)-b.mean(2)).abs().max().item()
    assert worst<1e-5,(kind,worst)
    mat,_=matrices(x.device)
    err=(invert(transform(b[:,:,:1],mat).squeeze(-2),mat)-b[:,:,0]).abs().max().item()
    assert err<1e-5,err
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=1e-4)
    p=[weights(ds[r]['rows']) for r in ROLES[:2]]
    cp=HERE/f'control_{kind}_{seed}.pt'
    logfile=HERE/f'train_{kind}_{seed}.csv'
    valfile=HERE/f'validation_{kind}_{seed}.csv'
    best=np.inf;start=time.perf_counter()
    with logfile.open('w') as log,valfile.open('w') as val:
        cw=csv.writer(log);cw.writerow(['update','physical_mse','first','last5','grad_norm','wall_seconds'])
        vw=None
        for step in range(steps+1):
            if step>0:
                parts=[batches(ds[role],rng.choice(len(prob),4,p=prob)) for role,prob in zip(ROLES[:2],p)]
                x,b,y=[torch.cat(a) for a in zip(*parts)]
                a=net(x,b)
                lead=(a-y).square().mean((0,1,3,4))
                loss=lead.mean()/.02**2
                opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                assert torch.isfinite(gn) and torch.isfinite(loss)
                opt.step()
                cw.writerow([step,float(lead.mean().detach()),float(lead[0].detach()),float(lead[-5:].mean().detach()),float(gn),time.perf_counter()-start])
            if step%150==0 or step==steps:
                objective,domains=score(net,ds)
                if vw is None:
                    vw=csv.DictWriter(val,fieldnames=['update','physical_mse','wall_seconds']+list(domains));vw.writeheader()
                vw.writerow(dict(update=step,physical_mse=objective,wall_seconds=time.perf_counter()-start,**domains))
                log.flush();val.flush()
                print(kind,seed,step,objective,flush=True)
                if objective<best:
                    best=objective;torch.save(dict(weights=net.state_dict(),arm=kind,seed=seed,best_step=step,best_physical=best,uniform_error=worst,dct_error=err,parameters=sum(p.numel() for p in net.parameters())),cp)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['global',*HEADS]);a.add_argument('--seed',type=int,default=42);a.add_argument('--steps',type=int,default=1800);o=a.parse_args()
    device();torch.set_num_threads(1)
    ds={r:data(r) for r in ROLES}
    if o.kind=='global':solve_global(ds)
    else:fit(o.kind,o.seed,o.steps,ds)
