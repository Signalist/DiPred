"""A learned relative precision for positions and physical-frame increments."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from hindcast_model import ResidualHead
from sequence_model import UNIT, low, synthesize

ARMS=("free", "clock", "shifted", "joint")


def precision_solve(point, step, weight):
    """Minimize squared position error plus precision-weighted edge error."""
    v=point.permute(0,3,4,2,1).float()
    j=step.permute(0,3,4,2,1).float()
    w=weight[:,0].permute(0,2,3,1).float()
    diagonal=1+w+F.pad(w[...,1:],(0,1))
    upper=torch.diag_embed(-w[...,1:],offset=1)
    normal=torch.diag_embed(diagonal)+upper+upper.transpose(-2,-1)
    influence=w[...,None]*j
    rhs=v+influence-F.pad(influence[...,1:,:],(0,0,0,1))
    lower=torch.linalg.cholesky_ex(normal,check_errors=False)[0]
    return torch.cholesky_solve(rhs,lower).permute(0,4,3,1,2).contiguous()


def clock_context(current):
    t=current[:,16:17]
    rate=current[:,17:18]
    return torch.cat((t,rate,t.square(),t*rate,t.square()*rate,torch.ones_like(t),
                      *(x for j in (1,2,3) for x in ((j*math.pi*t).sin(),(j*math.pi*t).cos()))),1)


class JointHead(ResidualHead):
    def __init__(self):
        width=12
        super().__init__(width)
        self.query[0]=nn.Conv2d(34,width,3,padding=1)
        self.encoder[0]=nn.Conv2d(32,width,3,padding=1)
        self.time=nn.Conv3d(width,width,(3,1,1),padding=(1,0,0))
        self.output=nn.Conv3d(width,4,1)
        self.log_weight=nn.Conv3d(width,1,1)
        for layer in (self.output,self.log_weight):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,current,support,base,direction,arm):
        b,s,channels,h,w=support.shape
        q=self.query(current.transpose(1,2).reshape(b*20,-1,h,w))
        k=self.encoder(support.reshape(b*s,channels,h,w)).reshape(b,s,self.width,h,w)
        logits=torch.einsum("btchw,bkchw->btkhw",q.reshape(b,20,self.width,h,w),k)/math.sqrt(self.width)
        matched=torch.einsum("btkhw,bkchw->btchw",logits.softmax(2),k)
        spatial=torch.cat((q,matched.reshape(b*20,self.width,h,w)),1)
        state=self.mix(spatial).reshape(b,20,self.width,h,w).transpose(1,2)
        latent=state+F.silu(self.time(state))
        readout=self.output(latent)
        pos,step=readout.chunk(2,dim=1)
        precision_input=clock_context(current) if arm=="clock" else latent
        weight=(1.5*self.log_weight(precision_input).tanh()).exp()
        if arm=="shifted":
            weight=weight.roll(7,dims=-1)
        output=pos+weight*step if arm=="free" else precision_solve(pos,step,weight)
        delta=synthesize(output*UNIT)
        unit=synthesize(low(direction))
        dims=(1,3,4)
        scale=(delta*unit).sum(dims,keepdim=True)/unit.square().sum(dims,keepdim=True).clamp_min(1e-12)
        return base+delta-scale*unit,latent,weight
