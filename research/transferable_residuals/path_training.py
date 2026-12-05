"""Matched supervision: next physical state on a true vs frozen forecast history."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import load
from fit_state import device,probability
from law import Law
from mean.mean_model import restore

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'utility'))
from dynamics import Evolution,context,raw
from biv_anchored import physical,fit2
from biv_defect import direction


@torch.no_grad()
def data(role,model,scale):
    obj=load(role);z=obj['z'].cuda();e=obj['e'].cuda();x,v=raw(z);w=torch.cat([model.location(b,scale.scale(b)) for b in z.split(8)])
    return z,x,v,w,e,obj['rows']


def route(history,path,y,arm):
    past=torch.cat((history[:,:,-4:],path),2)
    target=y-past[:,:,3:-1]
    if arm=='direct_residual':target=y-path
    return past.transpose(1,2),target.transpose(1,2)


def output(net,arm,z,w):
    if arm=='forecast_law':return direction('evolution',z,w,net,None)
    h,v=raw(z);seq=torch.cat((h[:,:,-4:],v+w),2);hist=context(seq[:,:,:-1])
    val=torch.cat([net(a) for a in hist.split(24)])
    # The identical network has a constant-velocity skip; subtract it for a zero-start direct residual.
    val=val-(hist[:,:,-1]-hist[:,:,-2])
    return val.unflatten(0,(len(h),20)).transpose(1,2)


@torch.no_grad()
def evaluate(net,arm,data):
    z,x,v,w,e,meta=data
    dd=torch.cat([output(net,arm,z[i:i+6],w[i:i+6]) for i in range(0,len(z),6)])
    return dd


def train(seed,arms):
    device();model=restore('biv',seed,2250);scale=Law('separable')
    tr=data('fit',model,scale);va=data('source_selection',model,scale)
    _,x,v,w,e,meta=tr
    weights=torch.tensor(probability(va[-1]),device='cuda',dtype=torch.float32)
    for arm in arms:
        torch.manual_seed(seed);net=Evolution().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        path,y=route(x,v+w,v+e,arm);rng=np.random.default_rng(seed)
        ids=rng.choice(len(meta),(2400,32),p=probability(meta));starts=rng.integers(0,20,size=(2400,32))
        best=float('inf');out=ROOT/f'path_{arm}_{seed}.pt'
        with (ROOT/f'path_{arm}_{seed}.csv').open('w') as f:
            wr=csv.writer(f);wr.writerow(['update','train_mse','gradient','source_transition_mse'])
            for step in range(2401):
                vt=None
                if step%150==0:
                    with torch.no_grad():
                        d=evaluate(net,arm,va)
                        vt=float(weights@((d+va[3]-va[4]).square().flatten(1).mean(1)))
                        if vt<best:
                            best=vt;torch.save(dict(weights=net.state_dict(),seed=seed,step=step,source=vt),out)
                if step==2400:wr.writerow([step,None,None,vt]);break
                ix=torch.tensor(ids[step],device='cuda');st=torch.tensor(starts[step],device='cuda')
                h=path[ix[:,None],st[:,None]+torch.arange(4,device='cuda')[None]].transpose(1,2)
                delta=net(h)
                if arm=='direct_residual':delta=delta-(h[:,:,-1]-h[:,:,-2])
                err=(delta-y[ix,st])/.02;loss=err.square().mean()
                opt.param_groups[0]['lr']=.001 if step<1500 else .00025
                opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step();wr.writerow([step,float(loss)*.02**2,float(g),vt])
                if vt is not None:f.flush()
        net.load_state_dict(torch.load(out)['weights']);net.eval()
        with torch.no_grad():
            delta=evaluate(net,arm,tr)
            coeff=fit2((tr[0],None,None,tr[4],tr[5]),tr[3],delta)
            (ROOT/f'path_{arm}_{seed}_coeff.json').write_text(json.dumps(coeff.tolist())+'\n')
            delta=evaluate(net,arm,va);pred=physical(va[3],delta,coeff);m=(pred-va[4]).square().flatten(1).mean(1)
            tmp=pd.DataFrame(va[-1]);tmp['mse']=m.cpu().numpy();tmp.to_csv(ROOT/f'path_{arm}_{seed}_windows.csv',index=False)
            print(arm,seed,coeff.tolist(),float(weights@m),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--arms',nargs='+',default=['forecast_law','direct_residual'])
    a=p.parse_args()
    for seed in a.seeds:train(seed,a.arms)
