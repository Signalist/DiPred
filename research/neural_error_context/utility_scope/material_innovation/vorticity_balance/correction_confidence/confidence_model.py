"""Calibrate the frozen low-band motion increment from legal fields."""

import torch
from torch import nn
from torch.nn import functional as F

from motion_controls import motion
from projected_phase import gather_order
from sequence_model import differences, low

UNIT = .07
WIDTH = 10


def input_fields(bank, delta, index, evidence, fixed):
    x = low(bank["x"])
    last = x[:,:,-1:]
    center = low(bank["spatial_midpoint"])
    native = low(bank["native"])
    d = low(delta)
    if evidence=="observed":
        a = motion(bank["x"])
        gain = torch.as_tensor(index.rate.map(fixed).to_numpy(),device=a.device,dtype=a.dtype)
        side = a*gain[:,None,None,None,None]
    else:
        side = low(bank["hindcast"])
        if evidence=="delayed":
            permutation = gather_order(bank["x"])[:,None,:,None,None]
            side = side.gather(2,permutation.expand_as(side))
        if evidence=="motion":
            a = motion(bank["x"])
            side = a*(side.square().sum(1,keepdim=True).sqrt()/a.square().sum(1,keepdim=True).clamp_min(1e-20).sqrt())
    context = torch.cat((x.flatten(1,2),side.flatten(1,2)),dim=1)
    from_zero = differences(d,torch.zeros_like(d[:,:,:1]))
    q = torch.cat((center-last,native-center,d,differences(center,last),from_zero,native-last),dim=1)
    lead = torch.arange(1,21,dtype=q.dtype,device=q.device)[None,None,:,None,None]
    dt = torch.as_tensor(index["dt"].to_numpy(),device=q.device,dtype=q.dtype)[:,None,None,None,None]
    clock = (lead*dt*2.5).expand(len(x),1,20,x.size(-2),x.size(-1))
    return (context/UNIT).asinh(),torch.cat(((q/UNIT).asinh(),clock),dim=1)


class Confidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.support = nn.Conv2d(64,WIDTH,3,padding=1)
        self.query = nn.Conv3d(13,WIDTH,(3,3,3),padding=1)
        self.mix = nn.Conv3d(2*WIDTH,WIDTH,(3,3,3),padding=1)
        self.output = nn.Conv3d(WIDTH,1,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,context,frames):
        a = F.silu(self.query(frames))
        b = F.silu(self.support(context)).unsqueeze(2).expand_as(a)
        z = F.silu(self.mix(torch.cat((a,b),dim=1)))
        return 2*self.output(z).sigmoid()


def correction(center, delta, a):
    if a.shape[-2:]!=(1,1):
        a = a.repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)
    return (center+delta)+(a-1)*delta
