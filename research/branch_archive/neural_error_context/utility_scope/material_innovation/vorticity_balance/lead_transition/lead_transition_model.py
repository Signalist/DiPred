"""Physical-frame residual decoding on a frozen twenty-step trajectory."""

import math

import torch
from torch import nn

from hindcast_model import ResidualHead
from sequence_model import UNIT, low, synthesize

ARMS=("direct","smoothed","edge","edge_proxy")


def differences(point, previous):
    return point-torch.cat((previous,point[:,:,:-1]),dim=2)


def lead_query(x, point, native, original):
    last=low(x[:,:,-1:])
    now, guide=low(point), low(native)
    dt=last-low(x[:,:,-2:-1])
    jump=differences(now,last)
    q=differences(guide,last)
    motion=torch.cat((jump,q,jump-q,dt.expand_as(jump)),1)
    return torch.cat((original,(motion/UNIT).asinh()),1)


class LeadHead(ResidualHead):
    def __init__(self,width=12):
        super().__init__(width)
        self.query[0]=nn.Conv2d(34,width,3,padding=1)
        self.encoder[0]=nn.Conv2d(32,width,3,padding=1)
        self.time=nn.Conv3d(width,width,(3,1,1),padding=(1,0,0))
        self.output=nn.Conv3d(width,4,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        difference=torch.eye(20)
        difference[1:,:-1]-=torch.eye(19)
        inverse=torch.linalg.inv(torch.eye(20)+difference.T@difference)
        self.register_buffer("inverse",inverse)
        self.register_buffer("gather_edges",inverse@difference.T)

    def decode(self,value,edge,arm):
        if arm=="direct":
            return value+edge
        if arm=="smoothed":
            return torch.einsum("st,bcthw->bcshw",self.inverse,value+edge)
        local=torch.einsum("st,bcthw->bcshw",self.inverse,value)
        increment=torch.einsum("st,bcthw->bcshw",self.gather_edges,edge)
        return local+increment

    def forward(self,current,support,base,direction,arm):
        b,s,channels,h,w=support.shape
        q=self.query(current.transpose(1,2).reshape(b*20,-1,h,w))
        k=self.encoder(support.reshape(b*s,channels,h,w)).reshape(b,s,self.width,h,w)
        logits=torch.einsum("btchw,bkchw->btkhw",q.reshape(b,20,self.width,h,w),k)/math.sqrt(self.width)
        matched=torch.einsum("btkhw,bkchw->btchw",logits.softmax(2),k)
        spatial=torch.cat((q,matched.reshape(b*20,self.width,h,w)),1)
        state=self.mix(spatial).reshape(b,20,self.width,h,w).transpose(1,2)
        latent=state+torch.nn.functional.silu(self.time(state))
        value,edge=self.output(latent).chunk(2,dim=1)
        delta=synthesize(self.decode(value,edge,arm)*UNIT)
        unit=synthesize(low(direction))
        axes=(1,3,4)
        coefficient=(delta*unit).sum(axes,keepdim=True)/unit.square().sum(axes,keepdim=True).clamp_min(1e-12)
        return base+delta-coefficient*unit,latent
