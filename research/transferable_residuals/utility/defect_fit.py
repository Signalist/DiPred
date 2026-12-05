"""Uniform exposure and common source-only selector for dynamics-defect rebuttals."""
import argparse
import csv
import time
import numpy as np
import pandas as pd
import torch
from issue_basis import ROOT,UNIT
from dynamics import defects,restore_evolution
from defect_net import DefectNet,defect_dictionary
from utility_fit import device,preload,equal,score
from utility_net import moments


@torch.no_grad()
def add_defect(data,evolution):
    z,w,s,e,rows=data
    parts=[defects(evolution,z[j:j+4],w[j:j+4]) for j in range(0,len(z),4)]
    return z,w,s,e,rows,torch.cat([a for a,b in parts]),torch.cat([b for a,b in parts])


def D(data,arm):return data[-1] if arm.startswith('kin') else data[-2]


@torch.no_grad()
def val(net,data):
    z,w,s,e,rows,*_=data
    dd=D(data,net.arm)
    y=torch.cat([net(z[j:j+4],w[j:j+4],s[j:j+4],dd[j:j+4])[0] for j in range(0,len(z),4)])
    tab=pd.DataFrame(rows).assign(loss=score(e,y).tolist(),base=score(e,w).tolist())
    groups=tab.groupby(['re','file'])[['loss','base']].mean().groupby('re').mean()
    ratios=groups.loss/groups.base
    return .5*(ratios.mean()+ratios.max()),ratios.tolist(),groups.loss.mean()


def fit(arm,seed,steps,tr,va):
    z,w,s,e,rows,*_=tr
    d=D(tr,arm)
    torch.manual_seed(seed)
    net=DefectNet(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.0001)
    idx=np.random.default_rng(seed).choice(len(z),(steps,4),p=equal(rows))
    base=f'utility_{arm}_{seed}';best=float('inf');start=time.perf_counter()
    with (ROOT/f'{base}_curve.csv').open('w',newline='') as f:
        log=csv.writer(f);log.writerow(['step','seconds','lr','train_loss','train_mse','gradient','encoder_gradient','selection','low_ratio','middle_ratio','high_ratio','source_mse'])
        for i in range(steps+1):
            valid=['']*5
            if i%150==0 or i==steps:
                key,gs,mse=val(net,va);valid=[key,*gs,mse]
                if key<best:
                    best=key
                    torch.save(dict(arm=arm,seed=seed,selected=i,selection=key,weights=net.state_dict()),ROOT/f'{base}_best.pt')
                print(arm,seed,i,round(key,5),round(mse*1e6,3),flush=True)
            lr=.0005 if i<900 else .000125;opt.param_groups[0]['lr']=lr
            row=['']*4
            if i<steps:
                ix=idx[i]
                y,m=net(z[ix],w[ix],s[ix],d[ix])
                mse=score(e[ix],y).mean()
                if arm.endswith('utility'):
                    u,_=defect_dictionary(z[ix],w[ix],d[ix])
                    target=moments(e[ix],w[ix],u)
                    loss=(m-target).square().mean()
                else:loss=mse/UNIT**2
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                enc=net.input.weight.grad.norm().item()
                assert torch.isfinite(grad)
                row=[loss.item(),mse.item(),grad.item(),enc]
                opt.step()
            log.writerow([i,time.perf_counter()-start,lr,*row,*valid])
            if i%150==0:f.flush()
    torch.save(dict(arm=arm,seed=seed,step=steps,weights=net.state_dict()),ROOT/f'{base}_last.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['defmix','kinmix','defutility','defdirect'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1800)
    a=p.parse_args();device();op=restore_evolution();tr=add_defect(preload('fit'),op);va=add_defect(preload('source_selection'),op)
    for arm in a.arms:
        for seed in a.seeds:fit(arm,seed,a.steps,tr,va)
