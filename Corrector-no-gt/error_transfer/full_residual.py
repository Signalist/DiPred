"""Directly supervised full-field corrector for one original DiPred trajectory."""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from flow import Native
from .data import ROOT


def name(width,interaction,objective,seed):
    return f"full_residual_w{width}_{interaction}_{objective}_s{seed}"


def weights(width,interaction,objective,seed):
    return ROOT/"weights"/(name(width,interaction,objective,seed)+".pt")


def draw(native,h):
    if torch.is_grad_enabled() and h.requires_grad:
        normalized=(h.contiguous()-native.mean)/native.std
        return native.net.rollout.__wrapped__(native.net,normalized,sign=0)*native.std+native.mean
    return native(h.contiguous())


class FrameBlock(nn.Module):
    def __init__(self,width,lag,interaction):
        super().__init__()
        self.lag=lag
        self.interaction=interaction
        self.spatial=nn.Conv2d(width,width,3,padding=1)
        self.combine=nn.Conv2d(3*width,width,1)

    def forward(self,z,n):
        a=F.silu(self.spatial(z)).unflatten(0,(n,20))
        if self.interaction=="temporal":
            t=torch.arange(20,device=z.device)
            left=a.index_select(1,(t-self.lag).clamp_min(0))
            right=a.index_select(1,(t+self.lag).clamp_max(19))
        else:
            # Same triple of inputs, parameters and learned spatial convolutions.
            # Shift channels within the same frame to remove future-frame interaction.
            left=a.roll(self.lag,2)
            right=a.roll(-self.lag,2)
        return z+self.combine(torch.cat((left,a,right),2).flatten(0,1))


class FullResidual(nn.Module):
    def __init__(self,width,interaction):
        super().__init__()
        if width<8 or interaction not in ("independent","temporal"):
            raise ValueError((width,interaction))
        self.width=width
        self.interaction=interaction
        self.history=nn.Sequential(nn.Conv2d(86,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,stride=2,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=2,dilation=2))
        self.future=nn.Conv2d(4,width,3,padding=1,stride=2)
        self.blocks=nn.ModuleList([FrameBlock(width,lag,interaction) for lag in (1,4)])
        self.decode=nn.Sequential(nn.Conv2d(width+4,width//2,3,padding=1),nn.SiLU(),nn.Conv2d(width//2,4,1))
        nn.init.zeros_(self.decode[-1].bias)
        nn.init.normal_(self.decode[-1].weight,std=.01)
        phase=torch.linspace(-1.,1.,20)
        self.register_buffer("lead",torch.stack((phase,phase.square()),1).view(1,20,2,1,1))

    def prepare(self,x):
        mu=x.mean(2,keepdim=True)
        scale=(x-mu).square().mean((1,2,3,4),keepdim=True).clamp_min(.005**2).sqrt()
        speed=x.square().mean((1,2,3,4),keepdim=True).clamp_min(.02**2).sqrt()
        return (mu,scale,speed,((x-mu)/scale).flatten(1,2))

    def forward(self,ctx,h,b,t):
        mu,scale,speed,initial=ctx
        n,c,nt,ny,nx=b.shape
        unit=torch.ones_like(mu[:,0])
        meta=torch.cat((mu[:,:,0]/speed[:,0],unit*(scale[:,0]/.02).log(),
                        unit*(speed[:,0]/.2).log(),unit*(t/(80+t)),unit*float(t==0)),1)
        env=self.history(torch.cat((initial,((h-mu)/scale).flatten(1,2),meta),1))
        bf=((b-mu)/scale).transpose(1,2)
        local=torch.cat((bf,self.lead.expand(n,-1,-1,ny,nx)),2).flatten(0,1)
        z=(self.future(local).unflatten(0,(n,20))+env[:,None]).flatten(0,1)
        for block in self.blocks:
            z=block(z,n)
        z=F.interpolate(z,size=(ny,nx),mode="bilinear",align_corners=False)
        heads=self.decode(torch.cat((z,local),1)).unflatten(0,(n,20)).transpose(1,2)*scale
        return heads[:,:2],heads[:,2:]


class Forecast:
    def __init__(self,width=32,interaction="independent",objective="direct",seed=42):
        self.base=Native()
        self.net=FullResidual(width,interaction).cuda().eval()
        ck=torch.load(weights(width,interaction,objective,seed),map_location="cuda")
        self.net.load_state_dict(ck["model"])

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.is_cuda or x.dtype!=torch.float32 or not len(x):
            raise ValueError("expected nonempty CUDA float32 input [batch,2,20,32,64]")
        if not 20<=horizon<=960 or horizon%20:
            raise ValueError("horizon must contain whole 20-frame windows, up to 960")
        ctx=self.net.prepare(x)
        h=x
        blocks=[]
        for t in range(0,horizon,20):
            b=draw(self.base,h)
            first,second=self.net(ctx,h,b,t)
            v=(b+first+second).contiguous()
            if observe is not None:
                observe(t,h,b,v)
            h=v
            blocks.append(h)
        return torch.cat(blocks,2)
