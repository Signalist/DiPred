"""Learn local spatial dynamics and identify a small flow operator from X before each forecast."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import device,probability
from prefix_reliability import batch,shift,validate
from external_data import ROOT


class Episode(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.width=12;self.window=4
        self.features=nn.Sequential(nn.Conv2d(10,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,6,1))
        self.prior=nn.Parameter(torch.zeros(12,8));self.ridge=nn.Parameter(torch.tensor(-4.))
        self.gate=nn.Sequential(nn.Conv2d(10,16,1),nn.SiLU(),nn.Conv2d(16,8,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,-1.)
        # Initial source prior carries the most recent level.
        with torch.no_grad():
            for c in (0,1):self.prior[c,c*4:(c+1)*4]=1.

    def phi(self,h,level):
        n=len(h);last=h[:,:,-1];diff=h[:,:,-1]-h[:,:,-2];slow=(last-h[:,:,0])/3
        if self.arm=='fixed_features':
            local=F.avg_pool2d(last,3,1,1)-last
            desc=torch.cat((local,diff-slow,slow.tanh()),1)
        else:
            z=torch.cat((torch.asinh(h.flatten(1,2)),torch.asinh(level)),1)
            desc=self.features(z).tanh()
        return torch.cat((last,diff,slow,desc),1)

    def episode(self,h,level):
        n=len(h)
        past=h[:,:,:-4].unfold(2,4,1).permute(0,2,1,5,3,4).reshape(-1,2,4,32,64)
        f=self.phi(past,level[:,None].expand(-1,13,-1,-1,-1).reshape(-1,2,32,64))
        f=f.reshape(n,13,12,32,64)[:,:,:,::2,::2].permute(0,1,3,4,2).reshape(n,-1,12)
        y=h[:,:,4:].unfold(2,4,1).permute(0,2,3,4,1,5)[:,:,::2,::2].reshape(n,-1,8)
        if self.arm=='misaligned':y=y.reshape(n,13,16,32,8).roll((3,7),(2,3)).reshape(n,-1,8)
        # Per-episode sufficient statistics, no instance-specific fit on true future states.
        gram=f.transpose(1,2)@f/f.shape[1];target=f.transpose(1,2)@y/f.shape[1]
        reg=(self.ridge.exp()+1e-4)*(gram.diagonal(dim1=-2,dim2=-1).mean(-1)).clamp_min(.01)
        eye=torch.eye(12,device=h.device)
        if self.arm=='offline':return self.prior[None].expand(n,-1,-1)
        return torch.linalg.solve(gram+reg[:,None,None]*eye,target+reg[:,None,None]*self.prior)

    def forward(self,x,q):
        n=len(x);mean=x.mean(2,keepdim=True)
        scale=(x-mean).square().mean((2,3,4),keepdim=True).clamp_min(1e-10).sqrt()
        h=(x-mean)/scale;r=(q-mean)/scale;level=mean[:,:,0]/.1
        ops=self.episode(h,level);hh=h[:,:,-4:];parts=[]
        hvar=F.avg_pool2d(h.square().mean(2),5,1,2).clamp_min(1e-8).log()
        inc=F.avg_pool2d(h.diff(dim=2).square().mean(2),5,1,2).clamp_min(1e-8).log()
        for j in range(0,20,4):
            f=self.phi(hh,level);p=(f.flatten(2).transpose(1,2)@ops).transpose(1,2).reshape(n,2,4,32,64)
            # Smooth finite extrapolation far outside the measured standardized amplitude.
            p=18*torch.tanh(p/18)
            ref=r[:,:,j:j+4]
            if self.arm not in ('history','fixed_features'):
                dist=F.avg_pool2d((ref-p).square().mean(2),5,1,2).clamp_min(1e-8).log()
                rs=F.avg_pool2d(ref.square().mean(2),5,1,2).clamp_min(1e-8).log()
                speed=F.avg_pool2d((p[:,:,-1]-hh[:,:,-1]).square(),5,1,2).clamp_min(1e-8).log()
                gain=self.gate(torch.cat((hvar,inc,dist,rs,speed),1)).sigmoid().reshape_as(ref)
                p=torch.lerp(p,ref,gain)
            parts.append(p);hh=p
        return mean+scale*torch.cat(parts,2)


def train(seed,arms,steps):
    device();x,q,y,meta=batch('fit');valid=batch('source_selection')
    ids=np.random.default_rng(seed).choice(len(meta),(steps,4),p=probability(meta))
    for arm in arms:
        torch.manual_seed(seed);net=Episode(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008);best=float('inf')
        records=[];rng=torch.Generator(device='cuda').manual_seed(seed+239)
        for i in range(steps+1):
            val=None
            if i%100==0 or i==steps:
                val=validate(net,valid)
                if np.mean(val)<best:
                    best=np.mean(val);torch.save(dict(weights=net.state_dict(),score=val,step=i),ROOT/f'episode_{arm}_{seed}.pt')
            if i==steps:records.append(dict(step=i,nominal=val[0],stress=val[1]));break
            ix=ids[i];h=x[ix];ref=shift(h,q[ix],'train',rng)
            pred=net(h,ref);unit=(h-h.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(1e-8)
            loss=((pred-y[ix]).square().flatten(1).mean(1)/unit).mean()
            opt.param_groups[0]['lr']=.0008 if i<1100 else .00022;opt.zero_grad(set_to_none=True);loss.backward()
            g=nn.utils.clip_grad_norm_(net.parameters(),2.)
            if not torch.isfinite(g):raise ValueError(f'nonfinite gradient at {i}')
            opt.step();records.append(dict(step=i,loss=float(loss),gradient=float(g),nominal=None if val is None else val[0],stress=None if val is None else val[1]))
        pd.DataFrame(records).to_csv(ROOT/f'episode_{arm}_{seed}.csv',index=False);print(arm,seed,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['learned','offline','misaligned','history']);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=1800)
    a=p.parse_args();train(a.seed,a.arms,a.steps)
