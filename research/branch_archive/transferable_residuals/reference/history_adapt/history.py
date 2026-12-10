"""X-only physical histories and prequential residual gating. Input/output [B,2,20,H,W]."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
EXPERTS = ('mean','last','drift','level_ar','increment_ar','spectral')
K = len(EXPERTS)
ARMS = ('backtest','no_backtest','no_ols','direct')


def local_pool(x):
    shape = x.shape
    v = x.reshape(-1, 1, *shape[-2:])
    return F.avg_pool2d(F.pad(v, (3,3,3,3), mode='replicate'), 7, 1).reshape(shape)


def stable_ar(y, horizon):
    """Four-lag ridge fitted jointly at all spatial sites, independently per example/channel."""
    b,c,t,h,w = y.shape
    p = 4
    design = torch.stack([y[:,:,p-k-1:t-k-1].flatten(2) for k in range(p)], 2).double()
    response = y[:,:,p:].flatten(2).double()
    gram = design @ design.transpose(-2,-1)
    reg = gram.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).clamp_min(1e-16)*.015
    weights = torch.linalg.solve(gram+reg[...,None]*torch.eye(p,device=y.device), (design @ response[...,None])).squeeze(-1)
    sub = torch.eye(p,device=y.device,dtype=torch.double)[:-1].expand(b,c,-1,-1)
    companion = torch.cat((weights[:,:,None], sub),2)
    radius = torch.linalg.eigvals(companion).abs().amax(-1).clamp_min(1.)
    powers = torch.arange(1,p+1,device=y.device)
    weights = (weights/radius[...,None].pow(powers)).float()
    past = list(y[:,:,-p:].unbind(2))[::-1];out=[]
    for j in range(horizon):
        new = sum(a*weights[:,:,k,None,None] for k,a in enumerate(past))
        past = [new,*past[:-1]];out.append(new)
    return torch.stack(out,2)


def experts(x,horizon=20):
    m = x.mean(2,keepdim=True)
    h = x-m
    last=x[:,:,-1:]
    lead=torch.arange(1,horizon+1,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    # Least-squares time derivative over the last four observed fields.
    slope=(x[:,:,-4:]*x.new_tensor([-.3,-.1,.1,.3])[None,None,:,None,None]).sum(2,keepdim=True)
    level=m+stable_ar(h,horizon)
    velocity=last+stable_ar(x.diff(dim=2),horizon).cumsum(2)
    # Per-wavenumber complex AR1 carries both phase and amplitude. Add the measured DC background.
    modes=torch.fft.rfft2(h,dim=(-2,-1))
    p=modes[:,:,:-1].abs().square().mean(2)
    cross=(modes[:,:,:-1].conj()*modes[:,:,1:]).mean(2)
    z=cross/(p+.01*p+1e-18)
    z=z/z.abs().clamp_min(1.)
    extrap=modes[:,:,-1:]*z[:,:,None].pow(lead)
    spectral=m+torch.fft.irfft2(extrap,s=x.shape[-2:],dim=(-2,-1))
    return torch.stack((m.expand_as(level),last.expand_as(level),last+lead*slope,level,velocity,spectral),2)


def features(x):
    mean=x.mean(2,keepdim=True)
    h=x-mean
    scale=(local_pool(h.square().mean(2))+.02*h.square().mean((2,3,4))[:,:,None,None]+1e-12).sqrt()
    normalized=h/scale[:,:,None]
    # Each truncation issues its own forecast with solely past-at-that-cut observations.
    # Disjoint target offsets expose early, medium, and late risk within the available history.
    back=[]
    for cut in (10,12):
        pred=experts(x[:,:,:cut],8)
        error=(pred-x[:,:,None,cut:cut+8]).square()
        back.append(torch.stack([error[:,:,:,a:b].mean(3) for a,b in ((0,2),(2,5),(5,8))],3))
    risk=torch.stack(back).mean(0)
    risk=(local_pool(risk)+.03*risk.mean((-2,-1),keepdim=True))/scale[:,:,None,None].square()
    risk=risk.clamp_min(1e-5).log().clamp(-10,10)
    issued=experts(x,20)
    normalized_issued=(issued-mean[:,:,None])/scale[:,:,None,None]
    return normalized,scale,mean,normalized_issued,risk


def risk_logits(risk,t=20):
    # First two, middle three and last three observed holdout residuals; constant beyond 8.
    idx=torch.tensor([0]*2+[1]*3+[2]*(t-5),device=risk.device)
    return -risk.index_select(3,idx)


class HistoryForecast(nn.Module):
    def __init__(self,arm='backtest'):
        super().__init__()
        self.arm=arm
        self.encoder=nn.Sequential(nn.Conv2d(40+4+2*K*3,32,3,padding=1),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,1),nn.SiLU())
        self.head=nn.Conv2d(32,2*K*20,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def from_features(self,fields):
        hist,s,m,issued,risk=fields
        n,c,t,h,w=hist.shape
        base=hist.flatten(1,2)
        if self.arm in ('direct','no_backtest'):
            evidence=base[:,:2*K*3]
        elif self.arm=='no_ols':
            evidence=torch.cat((risk[:,:,:3],risk[:,:,:3]),2).flatten(1,3)
        else:
            evidence=risk.flatten(1,3)
        f=torch.cat((base.asinh(),m[:,:,0].div(.1).asinh(),(s/.02).log().clamp(-12,8),evidence.asinh()),1)
        logits=self.head(self.encoder(f.contiguous(memory_format=torch.channels_last))).float().reshape(n,c,K,20,h,w)
        if self.arm=='direct':
            pred=(logits + .25*logits.tanh()).sum(2)/K**.5
        else:
            prior=risk_logits(risk)
            if self.arm=='no_backtest':prior=torch.zeros_like(prior)
            if self.arm=='no_ols':
                prior=prior[:,:,:3];logits=(logits[:,:,:3]+logits[:,:,3:])*.5;issued=issued[:,:,:3]
            weights=(prior+2.5*logits.tanh()).softmax(2)
            pred=(weights*issued).sum(2)
        return m+s[:,:,None]*pred

    def forward(self,x):
        if x.ndim!=5 or x.shape[1:3]!=(2,20):
            raise ValueError('Expected physical history [B,2,20,H,W].')
        if self.arm in ('direct','no_backtest'):
            m=x.mean(2,keepdim=True);h=x-m
            s=(local_pool(h.square().mean(2))+.02*h.square().mean((2,3,4))[:,:,None,None]+1e-12).sqrt()
            v=h/s[:,:,None]
            if self.arm=='direct':
                return self.from_features((v,s,m,None,None))
            issued=(experts(x)-m[:,:,None])/s[:,:,None,None]
            empty=s.new_zeros(len(x),2,K,3,*s.shape[-2:])
            return self.from_features((v,s,m,issued,empty))
        return self.from_features(features(x))


def restore_history(arm='backtest',seed=42,device='cuda',tag=''):
    ck=torch.load(ROOT/f'{arm}_{seed}{tag}.pt',map_location='cpu')
    model=HistoryForecast(arm)
    model.load_state_dict(ck['weights'])
    return model.to(device).eval().requires_grad_(False)
