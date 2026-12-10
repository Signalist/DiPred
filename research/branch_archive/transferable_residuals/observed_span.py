"""Learn a physical forecast relative to the spatial support of this single measured history."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from pathlib import Path
from prefix_reliability import batch,shift
from fit_state import device,probability
from external_data import ROOT


def coordinates(x,q,arm):
    n=len(x);m=x.mean(2,keepdim=True)
    h=(x-m).transpose(1,2).reshape(n,20,-1);r=(q-m).transpose(1,2).reshape_as(h)
    # eigh and the division in double precision keep nearly stationary cases well behaved.
    hd=h.double();a,u=torch.linalg.eigh(hd@hd.transpose(1,2))
    sv=a[:,-19:].flip(1).clamp_min(1e-12).sqrt()
    basis=(u[:,:,-19:].flip(2).transpose(1,2)@hd/sv[:,:,None]).float()
    if arm=='permuted':
        basis=basis.reshape(n,19,2,32,64).roll((9,17),(-2,-1)).reshape(n,19,-1)
    hc=h@basis.transpose(1,2);qc=r@basis.transpose(1,2)
    other=r-qc@basis
    return m,basis,hc,qc,other,sv.float()


class Span(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.time=nn.Sequential(nn.Linear(46,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,20))
        self.outside=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,20))
        for m in [self.time[-1],self.outside[-1]]:
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)

    def forward(self,x,q):
        m,b,h,r,other,sv=coordinates(x,q,self.arm)
        k=len(x);norm=sv[:,:,None]/(20**.5);h=h.transpose(1,2)/norm;r=r.transpose(1,2)/norm
        # All scalar gates use invariant quantities. Odd symmetrization fixes sign ambiguity.
        total=sv.square().sum(1).sqrt().clamp_min(1e-6)
        hist=(x-m).square().mean((1,2,3,4)).clamp_min(1e-14)
        ratio=(q-m).square().mean((1,2,3,4))/hist
        out=other.square().mean((1,2))/hist
        last=(q[:,:,0]-x[:,:,-1]).square().mean((1,2,3))/hist
        pace=x.diff(dim=2).square().mean((1,2,3,4))/hist
        context=torch.stack((ratio,out,last,pace,hist/.0004,(q-m).diff(dim=2).square().mean((1,2,3,4))/hist),1).clamp_min(1e-12).log()
        if self.arm=='project':return m+(r*norm).transpose(1,2).bmm(b).reshape(k,20,2,32,64).transpose(1,2)
        shared=context[:,None,:5].expand(-1,19,-1)
        spec=torch.cat((shared,(sv/total[:,None]).clamp_min(1e-10).log()[:,:,None]),2)
        a=torch.zeros_like(h) if self.arm=='no_history' else h
        path=torch.cat((torch.asinh(a),torch.asinh(r)),2)
        change=.5*(self.time(torch.cat((path,spec),2))-self.time(torch.cat((-path,spec),2)))
        coeff=(r+change)*norm
        gain=2*torch.sigmoid(self.outside(context))[:,:,None]
        field=coeff.transpose(1,2)@b+gain*other
        return m+field.reshape(k,20,2,32,64).transpose(1,2)


def train(seed,arms,steps):
    device();x,q,y,meta=batch('fit');valid=batch('source_selection')
    ids=np.random.default_rng(seed).choice(len(meta),(steps,8),p=probability(meta))
    from prefix_reliability import validate
    for arm in arms:
        torch.manual_seed(seed);net=Span(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
        choose=float('inf');log=[];rng=torch.Generator(device='cuda').manual_seed(seed+731)
        for step in range(steps+1):
            score=None
            if step%150==0 or step==steps:
                score=validate(net,valid)
                if np.mean(score)<choose:
                    choose=np.mean(score);torch.save(dict(weights=net.state_dict(),score=score,step=step),ROOT/f'span_{arm}_{seed}.pt')
            if step==steps:log.append(dict(step=step,nominal=score[0],shift=score[1]));break
            i=ids[step];h=x[i];qq=shift(h,q[i],'train',rng);unit=(h-h.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(1e-8)
            pred=net(h,qq);loss=((pred-y[i]).square().flatten(1).mean(1)/unit).mean()
            opt.param_groups[0]['lr']=.001 if step<2100 else .00025;opt.zero_grad(set_to_none=True);loss.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();log.append(dict(step=step,loss=float(loss),gradient=float(grad),nominal=score[0] if score else None,shift=score[1] if score else None))
        pd.DataFrame(log).to_csv(ROOT/f'span_{arm}_{seed}.csv',index=False);print(arm,seed,choose,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['learned','permuted','no_history']);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=3300)
    a=p.parse_args();train(a.seed,a.arms,a.steps)
