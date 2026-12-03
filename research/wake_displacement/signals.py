"""Equal-width observation summaries. Projections are data-independent."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def projection(x,width,seed):
    gen=torch.Generator().manual_seed(seed)
    w=torch.randn(x.shape[-1],width,generator=gen)/math.sqrt(x.shape[-1])
    return x@w.to(x)

def tiles(x):
    n,t,h,w,c=x.shape
    v=x.reshape(n,t,2,h//2,2,w//2,c)
    return torch.cat((v.mean((3,5)),v.square().mean((3,5)).clamp_min(1e-12).sqrt()),-1)

def summarize(x):
    sig=tiles(x)
    h=projection(sig[...,list(range(32))+list(range(64,96))+list(range(320,352))+list(range(384,416))],12,72)
    b=projection(sig[...,list(range(32,64))+list(range(96,128))+list(range(352,384))+list(range(416,448))],12,73)
    internal=projection(torch.cat((sig[...,128:320],sig[...,448:]),-1),12,74)
    external=projection(torch.cat((sig[...,:128],sig[...,320:448]),-1),12,75)
    return h,b,internal,external

def context(x,current=False):
    # Four fixed signed summaries over all 20 ordered frames plus current signal.
    gen=torch.Generator().manual_seed(76)
    w=torch.randn(20,4,generator=gen).to(x)/math.sqrt(20)
    if current:
        history=(x[...,None]*w.sum(0)).flatten(-2)
    else:
        hist=torch.einsum('ntyxc,tk->nyxck',x,w).flatten(-2)
        history=hist[:,None].expand(-1,20,-1,-1,-1)
    return torch.cat((x,history),-1)

def design(signals,mode):
    h,b,i,ext=signals
    shape=h[...,:1]
    t=torch.linspace(-1,1,20,device=h.device)[None,:,None,None,None].expand_as(shape)
    xy=torch.ones_like(shape)
    cy=xy*torch.arange(2,device=h.device)[None,None,:,None,None]
    cx=xy*torch.arange(2,device=h.device)[None,None,None,:,None]
    ctl=torch.cat((t,t.square(),cy,cx,h.square().mean(-1,keepdim=True).sqrt(),
                   b.square().mean(-1,keepdim=True).sqrt()),-1)
    if mode=='compressed_history':
        h=h.mean(1,keepdim=True).expand_as(h)
        ctl=ctl.clone()
        ctl[...,4]=h.square().mean(-1).sqrt()
    features=torch.cat((context(h),context(b,current=mode=='current_forecast'),
                        context(ext if mode=='external' else i),ctl),-1)
    if mode=='controls':
        features=torch.cat((torch.zeros_like(features[...,:-6]),ctl),-1)
    return features

class Head(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(channels,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return self.net(x).tanh()
