"""A common spatial reader for two-point coefficients and signed residual fields."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("scalar", "signed", "motion", "base_only", "observations")
WIDTH = 16
BASE = "fixed_blend"
FIELDS = ("signed", "motion", "base_only", "observations")


@dataclass
class Batch:
    full: torch.Tensor
    only_x: torch.Tensor
    signed: torch.Tensor
    motion: torch.Tensor
    history: torch.Tensor
    native: torch.Tensor
    scale: torch.Tensor
    centre: torch.Tensor
    axis: torch.Tensor


def pool(x):
    return F.avg_pool3d(x, (1, 4, 4))


def first_difference(x):
    return x - torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)


@torch.no_grad()
def build(fields, device="cuda"):
    x,h,n=(fields[k].to(device) for k in ("x","h","n"))
    assert x.shape == h.shape == n.shape and x.shape[1:] == (2,20,32,64)
    scale=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(0.003)
    past=pool(x)
    ref=past[:,:,-1:]
    old=pool(h)
    difference=pool(n-h)
    blend=old+.5*difference
    timing=torch.linspace(1/20,1,20,dtype=x.dtype,device=device)[None,None,:,None,None]
    rate=fields["rate"].to(device)[:,None,None,None,None]/2
    motion=first_difference(past)[:,:,-4:]
    motion_history=(motion/scale).asinh().flatten(1,2)[:,:,None]
    levels=((past[:,:,-4:]-ref)/scale).asinh().flatten(1,2)[:,:,None]
    timing_grid=timing.expand_as(old[:,:1])
    rate_grid=rate.expand_as(timing_grid)
    steady=motion.square().mean(2,keepdim=True).sqrt().expand_as(old)
    x_strength=past.square().mean(2,keepdim=True).sqrt().expand_as(old)
    support=torch.cat((levels.expand(-1,-1,20,-1,-1),motion_history.expand(-1,-1,20,-1,-1),timing_grid,rate_grid),dim=1)

    def features(middle, delta):
        pieces=(middle-ref,delta,first_difference(middle),first_difference(delta),steady,x_strength)
        return torch.cat((*[(part/scale).asinh() for part in pieces],support),dim=1)

    full=features(blend,difference)
    only_x=features(old,torch.zeros_like(difference))
    e,m=(fields[k].to(device) for k in ("signed","motion"))
    torch.testing.assert_close(e.norm(dim=1),m.norm(dim=1),rtol=4e-6,atol=1e-6)
    return Batch(full,only_x,(e/scale).asinh(),(m/scale).asinh(),h,n,scale,.5*(h+n),n-h)


def projection(field, axis):
    norm=axis.square().sum((1,3,4),keepdim=True)
    factor=(field*axis).sum((1,3,4),keepdim=True)/norm.clamp_min(1e-20)
    return factor*axis


class StateReader(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query=nn.Sequential(nn.Conv3d(channels,WIDTH,(1,3,3),padding=(0,1,1)),
                                 nn.SiLU(),nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.key=nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.value=nn.Conv3d(3,WIDTH,(1,3,3),padding=(0,1,1))
        self.mix=nn.Sequential(nn.Conv3d(2*WIDTH,WIDTH,3,padding=1),nn.SiLU(),
                               nn.Conv3d(WIDTH,32,1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self,p,ids,arm):
        inputs=p.only_x[ids] if arm=="observations" else p.full[ids]
        context=p.motion[ids] if arm=="motion" else p.signed[ids]
        if arm=="base_only":
            context=torch.zeros_like(context)
        time=torch.linspace(-3,0,4,device=context.device,dtype=context.dtype)[None,None,:,None,None]/4
        past=torch.cat((context,time.expand_as(context[:,:1])),dim=1)
        query=self.query(inputs)
        score=torch.einsum("bcthw,bcshw->btshw",query,self.key(past))/WIDTH**.5
        attend=torch.einsum("btshw,bcshw->bcthw",score.softmax(2),self.value(past))
        result=self.mix(torch.cat((query,attend),dim=1))
        weight=.5*result.mean((1,3,4),keepdim=True).tanh()
        along=weight*p.axis[ids]
        if arm=="scalar":
            extra=torch.zeros_like(along)
        else:
            count,channels,leads,height,width=result.shape
            value=F.pixel_shuffle(result.transpose(1,2).reshape(count*leads,channels,height,width),4)
            value=value.reshape(count,leads,2,height*4,width*4).transpose(1,2)*p.scale[ids]
            extra=value-projection(value,p.axis[ids])
        return p.centre[ids]+along+extra,along,extra
