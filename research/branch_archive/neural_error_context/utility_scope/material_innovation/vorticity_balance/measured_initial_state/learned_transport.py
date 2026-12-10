"""Transport a legal learned initial residual over adjacent grid positions."""

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE,pool

MODES=("transport_seed","parallel_seed","transport_motion","transport_mispaired","transport_blank")


def normalized(x,target):
    mag=x.square().sum(dim=1,keepdim=True).sqrt()
    goal=target.square().sum(dim=1,keepdim=True).sqrt()
    return x*(goal/mag.clamp_min(1e-8))


def make_features(part,x,initial,fixed):
    _,_,_,leader=part["features"]
    q=torch.cat((leader,(pool(fixed-part["c"])/SCALE).asinh()),dim=1)
    signal=pool(initial.unsqueeze(2)).squeeze(2)/SCALE
    motion=pool(x[:,:,-1:]-x[:,:,-2:-1]).squeeze(2)/SCALE
    miss=signal.roll((2,4),dims=(2,3))
    return q,signal,normalized(motion,signal),normalized(miss,signal)


def move(v,weight):
    n,c,h,w=v.shape
    hood=F.unfold(F.pad(v,(1,1,1,1),mode="replicate"),kernel_size=3).reshape(n,c,9,h,w)
    return (hood*weight.unsqueeze(1)).sum(dim=2)


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.init=nn.Sequential(nn.Conv2d(2,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,1,bias=False))
        self.query=nn.Sequential(nn.Conv3d(14,12,3,padding=1),nn.SiLU(),
                                 nn.Conv3d(12,12,(3,1,1),padding=(4,0,0),dilation=(4,1,1)),nn.SiLU())
        self.edge=nn.Conv3d(12,9,1)
        self.exogenous=nn.Conv3d(12,8,1)
        self.cell=nn.Conv2d(28,16,3,padding=1)
        self.read=nn.Sequential(nn.Conv3d(28,12,3,padding=1),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,query,initial,motion,mismatch,mode,reset=False):
        if mode=="transport_motion":
            initial=motion
        elif mode=="transport_mispaired":
            initial=mismatch
        elif mode=="transport_blank":
            initial=torch.zeros_like(initial)
        elif mode not in MODES:
            raise ValueError(mode)
        seed=self.init(initial)
        if reset:
            seed=torch.zeros_like(seed)
        query=self.query(query)
        context=query[:,:,1:]
        edges=self.edge(context).softmax(dim=1)
        drivers=self.exogenous(query).tanh().unbind(dim=2)
        before=seed
        states=[]
        for i,(current,weights) in enumerate(zip(context.unbind(dim=2),edges.unbind(dim=2))):
            memory=drivers[i] if mode=="parallel_seed" and i else before
            moved=move(memory,weights)
            proposal,gate=self.cell(torch.cat((current,moved,seed),dim=1)).chunk(2,dim=1)
            before=torch.lerp(moved,proposal.tanh(),gate.sigmoid())
            states.append(before)
        hidden=torch.stack(states,dim=2)
        read=self.read(torch.cat((context,hidden,seed.unsqueeze(2).expand_as(hidden)),dim=1))
        final=F.interpolate(read,size=(19,32,64),mode="trilinear",align_corners=True)*SCALE
        return F.pad(final,(0,0,0,0,1,0)),hidden
