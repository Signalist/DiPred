"""Exact space-time contractions for conditional linear responses."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .core import SCALE


class Response(nn.Module):
    def __init__(self,rank):
        super().__init__();self.rank=rank
        self.spatial=nn.Sequential(nn.Conv2d(18,40,3,padding=1),nn.GroupNorm(5,40),nn.SiLU(),
                                   nn.Conv2d(40,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,rank*2,1))
        self.lead=nn.Sequential(nn.Conv1d(6,32,1),nn.SiLU(),nn.Conv1d(32,rank,1))
        yy,xx=torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,64),indexing='ij')
        self.register_buffer('coords',torch.stack([yy,xx]))
    def forward(self,x,t,forecast):
        n=len(x);raw=self.spatial(torch.cat([x,self.coords.expand(n,-1,-1,-1)],1))
        a=raw.reshape(n,self.rank,-1).transpose(1,2)
        a=a/(a.square().mean(1,keepdim=True)+1e-4).sqrt()
        u=1+self.lead(t).transpose(1,2)
        return Factors(a,u)


class Factors:
    def __init__(self,a,t):self.a=a;self.t=t
    def gram(self):
        return (self.a.transpose(1,2)@self.a/self.a.size(1))*(self.t.transpose(1,2)@self.t/self.t.size(1))
    def rhs(self,e):
        parts=[((v@self.a)*t).sum(1) for v,t in zip(e.split(25,1),self.t.split(25,1))]
        return sum(parts)/(e.size(1)*e.size(2))
    def apply(self,z):
        return (self.t*z[:,None])@self.a.transpose(1,2)


class OutputLinear(nn.Module):
    """Channel-wise residual regression on actual output and legal context, optionally gated."""
    def __init__(self,gated):
        super().__init__();self.gated=gated;self.rank=16
        if gated:self.gate=nn.Sequential(nn.Linear(16,16),nn.Tanh(),nn.Linear(16,16))
    def forward(self,x,t,forecast):
        n=len(x);f=forecast.reshape(n,200,2,-1)/SCALE
        # Forecast plus a channel intercept and six corresponding spatial contexts.
        context=torch.stack([torch.ones_like(x[:,:2]),x[:,:2],x[:,2:4],x[:,4:6],x[:,6:8],
                             x[:,10:12],x[:,12:14]],2).flatten(3)
        gate=2*self.gate(x.mean((-2,-1))).sigmoid() if self.gated else x.new_ones(n,16)
        return LinearFactors(context,f,gate.reshape(n,2,8))


class LinearFactors:
    def __init__(self,c,f,gate):self.c=c;self.f=f;self.g=gate
    def gram(self):
        c,f=self.c,self.f
        cc=c@c.transpose(-1,-2)/c.size(-1);cf=(c*f.mean(1)[:,:,None]).mean(-1)
        ff=f.square().mean((1,3))
        g=torch.cat([torch.cat([cc,cf.unsqueeze(-1)],-1),torch.cat([cf,ff.unsqueeze(-1)],-1).unsqueeze(-2)],-2)
        g=g*self.g[:,:,:,None]*self.g[:,:,None,:]/2
        return torch.stack([torch.block_diag(v[0],v[1]) for v in g])
    def rhs(self,e):
        e=e.reshape_as(self.f)
        ce=(self.c*e.mean(1)[:,:,None]).mean(-1);fe=(self.f*e).mean((1,3))
        return (torch.cat([ce,fe[:,:,None]],2)*self.g/2).flatten(1)
    def apply(self,z):
        z=z.reshape_as(self.g)*self.g
        a=(z[:,:,:7,None]*self.c).sum(2)
        return (a[:,None]+self.f*z[:,None,:,7,None]).flatten(2)


def identify(g,h,lam,prior=None):
    g=g.double();h=h.double();r=g.size(-1)
    eye=torch.eye(r,device=g.device,dtype=g.dtype)
    pen=lam/r
    if prior is not None:h=h+pen*prior.double()
    chol=torch.linalg.cholesky((g+g.transpose(-1,-2))*.5+pen*eye)
    return torch.cholesky_solve(h.unsqueeze(-1),chol).squeeze(-1)


def solve_model(model,inputs,e,lam):
    f=model(*inputs);return f,identify(f.gram(),f.rhs(e),lam).float()
