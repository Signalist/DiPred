"""A capacity-matched, zero-window-mean residual readout."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from signed_state_model import prepare


ARMS = ("native_ordered", "native_reversed", "history_ordered", "native_current")
LAGS = (-4,-1,0,1,4)


def encode(obs, anchor, native, proxy, support, rate, arm):
    source = proxy if arm == "history_ordered" else native
    x, e, query, scale = prepare(obs,anchor,source,proxy,support,rate,"parallel")
    if arm=="native_reversed":
        # Keep the central Native frame, its local derivative, and all other query channels unchanged.
        message = torch.cat((query[:,:2],query[:,2:4].flip(2),query[:,4:6],
                             query[:,6:8].flip(2),query[:,8:]),dim=1)
    else:
        message = query
    return x,e,query,message,scale


class FrameAttention(nn.Module):
    def __init__(self):
        super().__init__()
        width = 12
        self.observe = nn.Conv2d(64,width,3,padding=1)
        self.embed = nn.Conv3d(12+width,16,(1,3,3),padding=(0,1,1))
        self.query = nn.Conv3d(16,width,1)
        self.key = nn.Conv3d(16,width,1)
        self.value = nn.Conv3d(16,width,1)
        self.key_position = nn.Parameter(torch.randn(width,len(LAGS))*.05)
        self.value_position = nn.Parameter(torch.randn(width,len(LAGS))*.05)
        self.decode = nn.Conv3d(16+width,16,(1,3,3),padding=(0,1,1))
        self.output = nn.Conv3d(16,2,1,bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, observed, error, query, neighbor, scale, arm):
        h = F.silu(self.observe(torch.cat((observed,error),dim=1)))
        stamp = h.unsqueeze(2).expand(-1,-1,query.size(2),-1,-1)
        central = F.silu(self.embed(torch.cat((query,stamp),dim=1)))
        source = F.silu(self.embed(torch.cat((neighbor,stamp),dim=1)))
        ticks = torch.arange(query.size(2),device=query.device)
        delays = query.new_tensor(LAGS,dtype=torch.long)
        available = ticks[:,None]+delays
        select = available.clamp(0,len(ticks)-1)
        mask = available.ge(0)&available.lt(len(ticks))
        if arm=="native_current":
            select = ticks[:,None].expand_as(select)
        q = self.query(central)
        k = (self.key(source)[:,:,select]+self.key_position[None,:,None,:,None,None]).tanh()
        v = (self.value(source)[:,:,select]+self.value_position[None,:,None,:,None,None]).tanh()
        affinity = (q.unsqueeze(3)*k).sum(1,keepdim=True)/sqrt(q.size(1))
        weights = affinity.masked_fill(~mask[None,None,:,:,None,None],-torch.inf).softmax(3)
        relation = (weights*v).sum(3)-self.value(central).tanh()
        decoded = F.silu(self.decode(torch.cat((central,relation),dim=1)))
        decoded = decoded-decoded.mean(2,keepdim=True)
        raw = self.output(decoded)*scale
        d = F.interpolate(raw,size=(20,32,64),mode="trilinear",align_corners=True)
        return d-d.mean(2,keepdim=True),relation
