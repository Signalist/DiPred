import argparse
import csv
import time
import numpy as np
import torch
from fit_state import device,probability
import importlib.util
from pathlib import Path
_module=importlib.util.spec_from_file_location("history_source_fit",Path(__file__).with_name("train.py"))
_src=importlib.util.module_from_spec(_module);_module.loader.exec_module(_src)
source=_src.source
from kriging import ROOT,context,KernelHistory

def prep(x):
    return [torch.cat(part) for part in zip(*(context(a) for a in x.split(6)))]

def fit(arm,seed,steps,tr,va,tag):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    x,y,row,ft=tr;xv,yv,rv,fv=va
    ids=rng.choice(len(x),(steps,8),p=probability(row));wv=torch.tensor(probability(rv),device='cuda',dtype=torch.float)
    m=KernelHistory(arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);best=float('inf')
    p=ROOT/f'kernel_{arm}_{seed}{tag}.pt';start=time.perf_counter()
    with p.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','train_mse','train_first','train_late','grad','val_mse','val_first','val_late','s'])
        for j in range(steps+1):
            val=[None,None,None]
            if j%125==0 or j==steps:
                with torch.no_grad():
                    pred=torch.cat([m.from_cache(xv[i:i+6],[a[i:i+6] for a in fv]) for i in range(0,len(xv),6)])
                    l=wv@(pred-yv).square().mean((1,3,4));val=[float(l.mean()),float(l[0]),float(l[-5:].mean())]
                    if val[0]<best:
                        best=val[0];tmp=p.with_suffix('.tmp');torch.save(dict(weights=m.state_dict(),seed=seed,arm=arm,step=j,best=best,budget=steps),tmp);tmp.replace(p)
            if j==steps:
                log.writerow([j,None,None,None,None,*val,time.perf_counter()-start]);break
            ix=ids[j]
            z=m.from_cache(x[ix],[a[ix] for a in ft])
            mse=(z-y[ix]).square().mean((0,1,3,4));loss=mse.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3)
            opt.param_groups[0]['lr']=.001 if j<steps*2/3 else .0003
            opt.step()
            log.writerow([j,float(mse.mean()),float(mse[0]),float(mse[-5:].mean()),float(grad),*val,time.perf_counter()-start])
            if j%125==0:f.flush()
    print(arm,seed,best,time.perf_counter()-start,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['calibrated','ignore_backtest','shared']);p.add_argument('--steps',type=int,default=1500);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--tag',default='')
    a=p.parse_args();device();tr=source('fit');va=source('source_selection')
    tr=(*tr,prep(tr[0]));va=(*va,prep(va[0]))
    for seed in a.seeds:
        for arm in a.arms:fit(arm,seed,a.steps,tr,va,a.tag)
