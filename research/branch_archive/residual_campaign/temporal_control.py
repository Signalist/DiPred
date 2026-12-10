"""Field adaptation of temporal GP priors and conditional covariance whitening.

Only the temporal factor varies. All arms retain the same legal marginal scale
and the separable Gaussian's channel and spatial correlations.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from common import load
from fit_state import device, probability
from law import Law

ROOT=Path(__file__).resolve().parent


def features(z,s):
    n=len(z)
    history,forward,correction=z[:,2:].reshape(n,3,2,20,32,64).unbind(1)
    values=[]
    for f in [history,forward,correction,s/.02]:
        values.extend([f.mean((2,3,4)),f.square().mean((2,3,4)).add(1e-8).log(),
                       f.diff(dim=2).square().mean((2,3,4)).add(1e-8).log()])
    return torch.cat(values,1)


def summaries(x, law):
    # Remove spatial and component factors before fitting the temporal factor.
    for axis,key in [(1,'c'),(3,'y'),(4,'x')]:
        fact=torch.linalg.cholesky(law.params[key])
        value=x.movedim(axis,0)
        x=torch.linalg.solve_triangular(fact,value.reshape(len(fact),-1),upper=False).reshape(value.shape).movedim(0,axis)
    u=x.transpose(1,2).flatten(2)
    return (u @ u.transpose(1,2))/u.shape[-1]


def prepare(role,law):
    d=load(role)
    xx=[]; yy=[]
    for a,b in zip(d['z'].split(6),d['e'].split(6)):
        z=a.cuda()
        s=law.scale(z)
        xx.append(features(z,s))
        yy.append(summaries(b.cuda()/s,law))
    return torch.cat(xx),torch.cat(yy),torch.tensor(probability(d['rows']),dtype=torch.float32,device='cuda')


def corr(a):
    d=a.diagonal(dim1=-2,dim2=-1).clamp_min(1e-9).rsqrt()
    return .995*a*d[...,None]*d[...,None,:]+.005*torch.eye(20,device=a.device)


class TimeLaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(24,24),nn.SiLU(),nn.Linear(24,210))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('init',torch.eye(20))
        self.register_buffer('mean',torch.zeros(24))
        self.register_buffer('std',torch.ones(24))

    def forward(self,x):
        indices=torch.tril_indices(20,20,device=x.device)
        vals=.15*self.head((x-self.mean)/self.std).tanh()
        L=self.init.repeat(len(x),1,1)
        L[:,indices[0],indices[1]]+=vals
        return corr(L@L.transpose(1,2))


def nll(R,Q):
    L=torch.linalg.cholesky(R)
    return (2*L.diagonal(dim1=1,dim2=2).log().sum(1)+torch.cholesky_solve(Q,L).diagonal(dim1=1,dim2=2).sum(1))/40


def train():
    device()
    law=Law('separable')
    with torch.no_grad():
        x,y,w=prepare('fit',law)
        vx,vy,vw=prepare('source_selection',law)
    torch.manual_seed(42)
    model=TimeLaw().cuda()
    pooled=corr((w[:,None,None]*y).sum(0))
    model.init.copy_(torch.linalg.cholesky(pooled))
    model.mean.copy_(w@x)
    model.std.copy_((w@(x-model.mean).square()).sqrt().clamp_min(.01))
    gap=torch.arange(20,device=x.device)[:,None]-torch.arange(20,device=x.device)[None,:]
    candidates=torch.linspace(.1,30,120,device=x.device)
    kernels=.95*torch.exp(-.5*(gap[None]/candidates[:,None,None])**2)+.05*torch.eye(20,device=x.device)
    idx=int(nll(kernels,(w[:,None,None]*y).sum(0).expand_as(kernels)).argmin())
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    best=float('inf'); logs=[]
    for step in range(1001):
        if step%50==0:
            with torch.no_grad():
                v=float(vw@nll(model(vx),vy))
                if v<best:
                    best=v
                    torch.save(dict(state=model.state_dict(),pooled=pooled,rbf=kernels[idx],length=candidates[idx].item(),step=step),ROOT/'temporal.pt')
        indices=torch.multinomial(w,48,replacement=True)
        loss=nll(model(x[indices]),y[indices]).mean()
        logs.append([step,float(loss.detach()),v if step%50==0 else None])
        if step<1000:
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    with (ROOT/'temporal_curve.csv').open('w') as f:
        c=csv.writer(f);c.writerow(['step','fit_batch_nll','source_nll']);c.writerows(logs)
    print('fit temporal control',best,'RBF length',float(candidates[idx]),flush=True)


class Temporal:
    def __init__(self):
        self.law=Law('separable')
        self.weights=torch.load(ROOT/'temporal.pt')
        self.net=TimeLaw().cuda().eval()
        self.net.load_state_dict(self.weights['state'])
        self.prior=torch.linalg.cholesky(self.law.params['t'])

    def sample(self,arm,z,s,prior):
        R=self.net(features(z,s)) if arm=='conditional_time' else self.weights[arm].expand(len(z),-1,-1)
        # Same realized spatial innovations, solve out old temporal correlation.
        h=(prior/s).permute(1,3,0,2,4,5)
        shape=h.shape
        a=torch.linalg.solve_triangular(self.prior,h.reshape(len(z),20,-1),upper=False)
        return (torch.linalg.cholesky(R)@a).reshape(shape).permute(2,0,3,1,4,5)*s


@torch.inference_mode()
def score():
    import pandas as pd
    from evaluate_v2 import Evaluator
    device()
    generator=Temporal()
    scorer=Evaluator('campaign')
    for role in ['source_selection','development','historical']:
        d=load(role)
        for j in range(0,len(d['rows']),2):
            sl=slice(j,j+2)
            z=d['z'][sl].cuda()
            s=generator.law.scale(z)
            base=generator.law.sample(s,32,torch.Generator(device='cuda').manual_seed(15004+j))
            meta=[dict(split=role,**r) for r in d['rows'][sl]]
            for arm in ['rbf','pooled','conditional_time']:
                scorer.ensemble(meta,arm,generator.sample(arm,z,s,base),d['e'][sl].cuda(),[32])
        for name,data in [('queries',scorer.out),('fields',scorer.fields)]:
            pd.DataFrame(data).to_csv(ROOT/f'temporal_{role}_{name}.csv.gz',index=False)
            data.clear()


if __name__=='__main__':
    train()
    score()
