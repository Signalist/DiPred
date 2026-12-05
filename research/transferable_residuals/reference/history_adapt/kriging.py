"""Locally estimated stationary increment covariance and X-only prequential calibration."""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

ROOT=Path(__file__).resolve().parent
P=(4,8)
def kernels(device):
    d=torch.arange(40,device=device,dtype=torch.double)
    kernel=[(d==0).double(),torch.exp(-d/2),torch.exp(-d/8)]
    kernel.extend(torch.exp(-.5*(d/l).square()) for l in (2,6,16,48))
    kernel.extend(torch.cos(2*torch.pi*d/l)*torch.exp(-d/(2*l)) for l in (4,7,11,17,26,40))
    k=torch.stack(kernel)
    # All columns describe comparable increments at observed lags despite widely differing length scales.
    return k/(1-k[:,1:12]).mean(1,keepdim=True)

def spatial_pool(a):
    h,w=a.shape[-2:]
    return F.avg_pool2d(a.reshape(-1,1,h,w),P).reshape(*a.shape[:-2],h//P[0],w//P[1])

def variogram(x):
    n,c,t,H,W=x.shape
    all_lags=torch.stack([(x[:,:,d:]-x[:,:,:-d]).square().mean(2) for d in range(1,t)],2)
    v=spatial_pool(all_lags)
    # Smooth neighbouring local estimates, preserve spatial layout; 5% global partial pooling.
    vk=v.reshape(-1,1,*v.shape[-2:])
    vk=F.avg_pool2d(F.pad(vk,(1,1,1,1),mode='replicate'),3,1).reshape_as(v)
    v=.70*v+.25*vk+.05*v.mean((-2,-1),keepdim=True)
    s=v.mean(2,keepdim=True).clamp_min(1e-12)
    return (v/s).permute(0,1,3,4,2).contiguous(),s

def estimate(x):
    n,c,t,H,W=x.shape;v,s=variogram(x);k=kernels(x.device)
    A=(k[:,:1]-k[:,1:t]).float()
    reliability=torch.arange(t-1,0,-1,device=x.device).float().sqrt()/t**.5
    vm=v*reliability;A=A*reliability
    # Multiplicative NNLS: nonnegative coefficients with an explicit 42-update budget.
    rhs=(vm@A.T).clamp_min(1e-10);g=A@A.T
    weights=torch.full_like(rhs,1./len(A))
    for i in range(42):
        weights=weights*rhs/(weights@g+.015*weights+1e-10)
    weights=weights.clamp_min(1e-5)
    return weights,v,s

def solve(x,weights,horizon):
    n,c,t,H,W=x.shape;b,_,gh,gw,K=weights.shape;k=kernels(x.device)
    kh,kw=P
    cov=weights.double()@k
    query=torch.arange(t+horizon,device=x.device)
    lag=(query[:t,None]-query[None,:]).abs()
    blocks=cov[...,lag]
    obs=blocks[...,:t]
    eye=torch.eye(t,device=x.device,dtype=torch.double)
    noise=(cov[...,0,None,None]*1e-5).clamp_min(1e-10)
    rhs=blocks[...,t:]
    both=torch.linalg.solve(obs+eye*noise,torch.cat((rhs,torch.ones_like(rhs[...,:1])),dim=-1))
    cross=both[...,:-1];unit=both[...,-1:]
    # Universal kriging estimates the constant field level separately at each physical grid point.
    matrix=cross+unit*(1.-cross.sum(-2,keepdim=True))/unit.sum(-2,keepdim=True)
    pixels=x.reshape(b,c,t,gh,kh,gw,kw).permute(0,1,3,5,4,6,2).reshape(b,c,gh,gw,kh*kw,t)
    mean=x.mean(2,keepdim=True)
    pixels=pixels-pixels.mean(-1,keepdim=True)
    pred=pixels@matrix.float()
    return mean+pred.reshape(b,c,gh,gw,kh,kw,horizon).permute(0,1,6,2,4,3,5).reshape(b,c,horizon,H,W)


def context(x):
    w,v,s=estimate(x)
    back=[]
    for cut in (10,12):
        obs=x[:,:,:cut];target=x[:,:,cut:cut+8]
        tmp=estimate(obs)[0]
        fields=(obs.mean(2,keepdim=True),obs[:,:,-1:],solve(obs,tmp,8))
        back.append(torch.stack([spatial_pool((q-target).square().mean(2)) for q in fields],2))
    risk=torch.stack(back).mean(0)/s
    g=torch.cat((v.permute(0,1,4,2,3),risk.clamp_min(1e-7).log().clamp(-12,12)),2).flatten(1,2)
    return w,g

class KernelHistory(nn.Module):
    def __init__(self,arm='calibrated'):
        super().__init__();self.arm=arm;K=13
        self.net=nn.Sequential(nn.Conv2d(44,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,2*K,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def from_cache(self,x,feature):
        w,f=feature
        if self.arm=='analytic':return solve(x,w,20)
        if self.arm=='shared':
            f=torch.ones_like(f);w=torch.ones_like(w)/w.shape[-1]
        if self.arm=='ignore_backtest':
            f=f.reshape(len(f),2,22,*f.shape[-2:])
            f=torch.cat((f[:,:,:19],f[:,:,16:19]),2).flatten(1,2)
        delta=self.net(f).reshape(len(f),2,-1,*f.shape[-2:]).permute(0,1,3,4,2)
        if self.arm=='shared':
            delta=delta.mean((2,3),keepdim=True).expand_as(w)
        bound=4. if self.arm=='shared' else 2.5
        return solve(x,w*(bound*delta.tanh()).exp(),20)
    def forward(self,x):
        if self.arm=='analytic':
            return solve(x,estimate(x)[0],20)
        if self.arm=='ignore_backtest':
            w,v,_=estimate(x)
            g=torch.cat((v,v[...,:3]),-1).permute(0,1,4,2,3).flatten(1,2)
            return self.from_cache(x,(w,g))
        if self.arm=='shared':
            gh,gw=x.shape[-2]//P[0],x.shape[-1]//P[1]
            w=x.new_ones(len(x),2,gh,gw,13);g=x.new_ones(len(x),44,gh,gw)
            return self.from_cache(x,(w,g))
        return self.from_cache(x,context(x))

def restore_kernel(arm='calibrated',seed=42,device='cuda',tag=''):
    model=KernelHistory(arm)
    if arm!='analytic':
        ck=torch.load(ROOT/f'kernel_{arm}_{seed}{tag}.pt',map_location='cpu')
        model.load_state_dict(ck['weights'])
    return model.to(device).eval().requires_grad_(False)
