"""Supervise a local evolution operator on true fit-field transitions; measure path defect pre-outcome."""
import csv
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from issue_basis import ROOT,UNIT,cache,device
from utility_fit import equal,preload


def raw(z):
    m=.1*z[:,:2,None]
    x=m+UNIT*z[:,2:42].reshape(-1,2,20,32,64)
    v=m+UNIT*z[:,42:82].reshape_as(x)
    return x,v


class Evolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Conv2d(8,48,3,padding=1)
        self.local=nn.Sequential(nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1))
        self.out=nn.Conv2d(48,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        delta=x[:,:,1:]-x[:,:,:-1]
        a=self.inp(torch.cat((x[:,:,-1]/.1,(delta/UNIT).flatten(1,2)),1))
        return delta[:,:,-1]+UNIT*self.out(torch.nn.functional.silu(a+self.local(a)))


def restore_evolution(seed=42):
    model=Evolution().cuda().eval()
    model.load_state_dict(torch.load(ROOT/('utility_evolution.pt' if seed==42 else f'utility_evolution_{seed}.pt'))['weights'])
    return model


def context(path):
    # [N,2,L,H,W] -> [N*(L-3),2,4,H,W]
    return path.unfold(2,4,1).permute(0,2,1,5,3,4).flatten(0,1)


@torch.no_grad()
def defects(net,z,w):
    x,v=raw(z)
    p=v+w
    seq=torch.cat((x[:,:,-4:],p),2)
    hist=context(seq[:,:,:-1])
    assumed=hist[:,:,-1]-hist[:,:,-2]
    delta=(seq[:,:,4:]-seq[:,:,3:-1]).transpose(1,2).flatten(0,1)
    netdelta=torch.cat([net(h) for h in hist.split(24)])
    to_field=lambda a:a.unflatten(0,(len(x),20)).transpose(1,2)
    return to_field(netdelta-delta),to_field(assumed-delta)


def train(seed=42,training=None,validation=None,tag=None):
    device()
    tr=preload('fit') if training is None else training
    va=preload('source_selection') if validation is None else validation
    label=tag or ('utility_evolution' if seed==42 else f'utility_evolution_{seed}')
    x,v=raw(tr[0]); traj=torch.cat((x,v+tr[3]),2).transpose(1,2)
    vx,_=raw(va[0])
    hist=context(vx[:,:,:-1]); tgt=(vx[:,:,4:]-vx[:,:,3:-1]).transpose(1,2).flatten(0,1)
    weight=torch.tensor(equal(va[-1]),device='cuda',dtype=torch.float32)
    torch.manual_seed(seed);net=Evolution().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(seed);ids=rng.choice(len(traj),(2400,32),p=equal(tr[-1]));starts=rng.integers(0,36,size=(2400,32))
    best=float('inf')
    with (ROOT/f'{label}_curve.csv').open('w',newline='') as f:
        log=csv.writer(f);log.writerow(['step','seconds','train_mse','gradient','source_observed_mse','relative_to_constant_velocity'])
        start=time.perf_counter()
        for i in range(2401):
            val=['','']
            if i%150==0:
                with torch.no_grad():
                    ds=torch.cat([net(a) for a in hist.split(24)])
                    err=(ds-tgt).square().flatten(1).mean(1).reshape(len(vx),16).mean(1)
                    score=(weight@err).item()
                    if i==0:prior=score
                    if score<best:
                        best=score
                        torch.save(dict(weights=net.state_dict(),step=i,observed_mse=score),ROOT/f'{label}.pt')
                    val=[score,score/prior]
                    print(i,val,flush=True)
            row=['','']
            if i<2400:
                ix=torch.tensor(ids[i],device='cuda')
                st=torch.tensor(starts[i],device='cuda')
                h=traj[ix[:,None],st[:,None]+torch.arange(4,device='cuda')[None]].transpose(1,2)
                y=traj[ix,st+4]-h[:,:,-1]
                loss=((net(h)-y)/UNIT).square().mean()
                opt.param_groups[0]['lr']=.001 if i<1500 else .00025
                opt.zero_grad(set_to_none=True);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step();row=[loss.item()*UNIT**2,grad.item()]
            log.writerow([i,time.perf_counter()-start,*row,*val])
            if i%150==0:f.flush()


if __name__=='__main__':
    import sys
    for training_seed in (list(map(int,sys.argv[1:])) or [42]):train(training_seed)
