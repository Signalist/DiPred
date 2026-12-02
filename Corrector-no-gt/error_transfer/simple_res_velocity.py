"""Spatial and temporal velocity messages for a single frozen diffusion forecast."""
import torch
from torch import nn
import torch.nn.functional as F

from .field_warp import warp

POOL_ARMS=("pool_fixed","pool_mean","pool_wave","trend","unsigned_trend","pool_shared","pool_magnitude","pool_fixed_mean")
LAGS = (4, 20)
RADII = (4., 12.)


def sources(history, point, arm):
    if arm=="same_frame":
        return point,point
    timeline=torch.cat((history,point),2)
    frames=[timeline[:,:,20-lag:40-lag] for lag in LAGS]
    if arm=="bag":
        frames=[v.mean(2,keepdim=True).expand_as(v) for v in frames]
    return frames


class VelocityCorrespondence(nn.Module):
    def __init__(self,head,arm,std,scale):
        super().__init__()
        self.head=head
        self.arm=arm
        self.register_buffer("physical_units",std.detach().clone()/scale)
        self.observe=None

    def forward(self,h,p):
        x=torch.cat((h,p),1).contiguous(memory_format=torch.channels_last_3d)
        hidden=self.head.net[:4](x)
        output=self.head.net[4]
        # Four pairs of outputs, each reading two hidden channels. Summing them
        # restores the original dense 8-to-2 convolution, including its one bias.
        kernel=output.weight.reshape(2,4,2,3,3,3).transpose(0,1).reshape(8,2,3,3,3)
        pairs=F.conv3d(hidden,kernel,padding=1,groups=4).unflatten(1,(4,2))
        direct=pairs.sum(1)+output.bias.view(1,2,1,1,1)
        shift=pairs[:,1].tanh()
        velocity=sources(h,p,self.arm)
        if self.arm in POOL_ARMS:
            pooled=[]
            for v in velocity:
                mean=v.mean(2,keepdim=True)
                if self.arm in ("trend","unsigned_trend"):
                    change=v[:,:,10:].mean(2,keepdim=True)-v[:,:,:10].mean(2,keepdim=True)
                    if self.arm=="unsigned_trend":
                        change=change.abs()
                    coefficient=hidden[:,6:8].tanh()
                    mean=mean+(coefficient-coefficient.mean(2,keepdim=True))*change
                pooled.append(mean.expand_as(v))
            if self.arm in ("pool_shared","pool_magnitude"):
                center=(pooled[0]+pooled[1])*.5
                contrast=(pooled[0]-pooled[1]).abs()*.5 if self.arm=="pool_magnitude" else 0.
                pooled=[center+contrast,center-contrast]
            velocity=pooled
        result=direct
        for k,(radius,v) in enumerate(zip(RADII,velocity)):
            displacement=radius*shift
            sampled=v if self.arm in ("fixed","pool_fixed","pool_shared","pool_magnitude","pool_fixed_mean") else warp(v,displacement)
            gain=pairs[:,k+2].tanh()
            message=gain*(sampled-p)*self.physical_units
            if self.arm in ("pool_mean","pool_fixed_mean"):
                message=message.mean(2,keepdim=True).expand_as(message)
            elif self.arm=="pool_wave":
                message=message-message.mean(2,keepdim=True)
            result=result+message
            if self.observe is not None:
                self.observe(k,displacement,gain,message)
        return result


