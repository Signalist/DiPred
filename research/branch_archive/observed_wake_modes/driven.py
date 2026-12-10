"""Legal source readout and a neural four-frame transport or matched mixing gate."""
import torch
from torch import nn
from torch.nn import functional as F
from modes import physical

SPEEDS=(-2.,-1.,0.,.5,1.,1.5,2.,3.)
LAG=4


def coherence(v):
    old,new=v[:,:,:-LAG],v[:,:,LAG:,: ,16:48]
    scores=[]
    for speed in SPEEDS:
        shift=int(LAG*speed)
        shifted=old[...,16-shift:48-shift]
        dot=(shifted*new).mean((1,2,3,4))
        scale=(shifted.square().mean((1,2,3,4))*new.square().mean((1,2,3,4))).clamp_min(1e-18).sqrt()
        scores.append(dot/scale)
    return torch.stack(scores,1)


def motion_context(pixel):
    hist=physical(pixel[:,:,0,:],None)
    native=physical(pixel[:,:,1,:],None)
    hc=coherence(hist)
    bc=coherence(native-native.mean(2,keepdim=True))
    norms=torch.stack([v.square().mean((1,2,3,4)).sqrt()/.02 for v in (hist,native)],1)
    return torch.cat((hc,bc,norms),1)


def move(field,dx):
    n,c,t,h,w=field.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=field.device),torch.arange(w,device=field.device),indexing='ij')
    gx=2*(xx[None,None]-dx[:,:,None,None])/(w-1)-1
    gy=(2*yy/(h-1)-1).expand_as(gx)
    grid=torch.stack((gx,gy),-1).reshape(n*t,h,w,2)
    flat=field.transpose(1,2).reshape(n*t,c,h,w)
    return F.grid_sample(flat,grid,align_corners=True).reshape(n,t,c,h,w).transpose(1,2)


class Driven(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(19,20),nn.SiLU(),nn.Linear(20,2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,source,context,arm,intervention=None):
        t=source.shape[2]
        leads=torch.linspace(-1,1,t,device=source.device).expand(len(source),-1)
        z=torch.cat((context[:,None].expand(-1,t,-1),leads[:,:,None]),-1)
        g,v=self.net(z).tanh().unbind(-1)
        index=(torch.arange(t,device=source.device)-LAG).clamp_min(0)
        previous=source.index_select(2,index)
        age=torch.arange(t,device=source.device)-index
        if intervention=='flip':
            v=-v
        if intervention=='stop':
            v=torch.zeros_like(v)
        if arm=='transport':
            second=move(previous,3*v*age)
            return source+g[:,None,:,None,None]*second
        if arm=='mix':
            return source+g[:,None,:,None,None]*previous+v[:,None,:,None,None]*source
        raise ValueError(arm)
