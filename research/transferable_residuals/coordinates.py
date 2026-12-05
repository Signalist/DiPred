"""Local, measured innovation units for portable residual regression."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import load
from fit_state import device,probability

ROOT=Path(__file__).resolve().parent
BASE=.02
ARMS=['fixed','weighted','coordinate_physical','coordinate']


def raw(z):
    n=len(z);mean=z[:,:2,None]*.1
    x,v,c=z[:,2:].reshape(n,3,2,20,32,64).unbind(1)
    return mean,BASE*x,BASE*v,BASE*c


def units(h):
    variance=sum((h[:,:,k:]-h[:,:,:-k]).square().mean(2) for k in [1,4,8])/6
    avg=F.avg_pool2d(F.pad(variance,(3,3,3,3),mode='replicate'),7,1)
    total=variance.mean((-2,-1),keepdim=True)
    return (.8*avg+.2*total).clamp_min(1.e-12).sqrt()[:,:,None]


class Point(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.input=nn.Conv2d(122,48,1)
        self.near=nn.Sequential(nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1))
        self.far=nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1))
        self.out=nn.Conv2d(48,40,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,z,u=None):
        m,h,v,c=raw(z)
        if self.arm.startswith('coordinate'):
            scale=units(h) if u is None else u
        else: scale=h.new_full((len(z),2,1,1,1),BASE)
        x=torch.cat([(m/(5*scale)).squeeze(2),(h/scale).flatten(1,2),(v/scale).flatten(1,2),(c/scale).flatten(1,2)],1)
        a=self.input(x)
        y=a+self.near(a)+F.interpolate(self.far(a),size=a.shape[-2:],mode='bilinear',align_corners=False)
        return scale*self.out(F.silu(y)).reshape_as(h)


def load_point(arm,seed=42):
    path=ROOT/f'coord_{arm}_{seed}.pt'
    data=torch.load(path,map_location='cuda')
    net=Point(arm).cuda().eval()
    net.load_state_dict(data['weights']);return net


def get(role):
    p=load(role);z=p['z'].cuda();e=p['e'].cuda()
    u=torch.cat([units(raw(a)[1]) for a in z.split(8)])
    return z,e,u,p['rows']


@torch.no_grad()
def val(net,data):
    z,e,u,rows=data
    pred=torch.cat([net(z[i:i+8],u[i:i+8]) for i in range(0,len(z),8)])
    err=(e-pred).square().mean((1,2,3,4))
    base=e.square().mean((1,2,3,4))
    res=[]
    for group in sorted({r['re'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['re']==group]
        res.append(float(err[ids].mean()/base[ids].mean()))
    return float(np.mean(res)),res


def train(seed,arms,steps):
    device();fit=get('fit');v=get('source_selection')
    z,e,u,rows=fit
    for arm in arms:
        torch.manual_seed(seed);net=Point(arm).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0001)
        order=np.random.default_rng(seed).choice(len(rows),(steps,8),p=probability(rows))
        tag=f'coord_{arm}_{seed}';best=float('inf');start=time.monotonic()
        with (ROOT/(tag+'.csv')).open('w') as f:
            wr=csv.writer(f);wr.writerow(['step','loss','grad','source_equal_Re_ratio','seconds'])
            for step in range(steps+1):
                score=None
                if step%150==0 or step==steps:
                    score,groups=val(net,v)
                    if score<best:
                        best=score
                        torch.save(dict(arm=arm,step=step,score=score,Re_ratios=groups,weights=net.state_dict()),ROOT/(tag+'.pt'))
                if step==steps:
                    wr.writerow([step,None,None,score,time.monotonic()-start]);break
                ix=order[step];pred=net(z[ix],u[ix])
                weight=u[ix] if arm in ['weighted','coordinate'] else BASE
                loss=((e[ix]-pred)/weight).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                if not torch.isfinite(grad):raise ValueError('nonfinite gradient')
                opt.step();wr.writerow([step,float(loss.detach()),float(grad),score,time.monotonic()-start])
                if score is not None:f.flush()
        print(tag,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=3600)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS);a=p.parse_args();train(a.seed,a.arms,a.steps)
