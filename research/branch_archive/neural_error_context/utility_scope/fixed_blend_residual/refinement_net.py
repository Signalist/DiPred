"""Capacity-matched direct, in-span and signed out-of-span residual heads."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

ARMS=("direct","span","outside","unsigned_outside")


@dataclass
class Pack:
    support: torch.Tensor
    query: torch.Tensor
    mean: torch.Tensor
    difference: torch.Tensor
    scale: torch.Tensor


def coarse(x):
    return F.avg_pool3d(x,(1,4,4))


def build(x,signed,rate,native,specialist,additive):
    x,signed,native,specialist,additive=(v.cuda().contiguous() for v in (x,signed,native,specialist,additive))
    norm=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.003)
    history=coarse(x/norm)
    past=(history[:,:,-1],history.mean(2),history[:,:,-1]-history[:,:,-5],history.diff(dim=2).square().mean(2).sqrt())
    support=torch.cat(tuple(v.asinh() for v in past)+((signed/norm).asinh().flatten(1,2),),dim=1)
    mean=(specialist+additive)*.5
    difference=additive-specialist
    seq=coarse(mean/norm)
    delta=coarse(difference/norm)
    raw=coarse((native-mean)/norm)
    delta_t=seq-torch.cat((seq[:,:,:1],seq[:,:,:-1]),dim=2)
    age=torch.linspace(.05,1.,20,device=x.device,dtype=x.dtype).view(1,1,20,1,1)
    clock=torch.as_tensor(rate,device=x.device,dtype=x.dtype).view(-1,1,1,1,1)*.5
    query=torch.cat((seq.asinh(),delta.asinh(),raw.asinh(),delta_t.asinh(),
                     age.expand_as(seq[:,:1]),clock.expand_as(seq[:,:1])),dim=1)
    assert support.shape[1:]==(16,8,16) and query.shape[1:]==(10,20,8,16)
    return Pack(support,query,mean,difference,norm)


def project(delta,difference):
    reduce=(1,3,4)
    energy=difference.square().mean(reduce,keepdim=True)
    alpha=(delta*difference).mean(reduce,keepdim=True)/energy.clamp_min(1e-20)
    return torch.where(energy>1e-20,alpha*difference,0)


def causal(layer,x):
    return layer(F.pad(x,(0,0,0,0,2,0)))


class RefineHead(nn.Module):
    def __init__(self):
        super().__init__()
        width=8
        self.observed=nn.Sequential(nn.Conv2d(16,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,1))
        self.query=nn.Conv3d(10,width,3,padding=(0,1,1))
        self.state=nn.Conv3d(width,width,3,padding=(0,1,1))
        self.out=nn.Conv3d(width,32,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,p,ids,arm):
        support=p.support[ids]
        if arm=="unsigned_outside":
            support=torch.cat((support[:,:8],support[:,8:].abs()),dim=1)
        start=self.observed(support).unsqueeze(2)
        query=causal(self.query,p.query[ids])
        state=F.silu(causal(self.state,F.silu(start+query)))
        out=self.out(state)
        n,c,t,h,w=out.shape
        delta=F.pixel_shuffle(out.transpose(1,2).reshape(n*t,c,h,w),4)
        delta=delta.reshape(n,t,2,h*4,w*4).transpose(1,2)*p.scale[ids]
        if arm=="span":
            delta=project(delta,p.difference[ids])
        elif arm in ("outside","unsigned_outside"):
            delta=delta-project(delta,p.difference[ids])
        return p.mean[ids]+delta,delta,state
