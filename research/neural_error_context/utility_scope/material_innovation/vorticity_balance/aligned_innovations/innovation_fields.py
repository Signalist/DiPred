"""Local attention between signed vector fields on a registered physical clock."""

import torch
from torch import nn
from torch.nn import functional as F

from sequence_model import UNIT, differences, low, synthesize

ARMS = ("current", "aligned", "mismatched", "history")
LAGS = (-4,-2,0,2,4)


def scalar_frame(value, rate, grid):
    if value.ndim==1:
        value = value[None].expand(len(rate),-1)
    return value[:,None,:,None,None].expand(-1,1,-1,*grid)


def current_fields(x, center, native, history, rate):
    last = low(x[:,:,-1:])
    motion = (last-low(x[:,:,-2:-1])) / rate[:,None,None,None,None]
    c = low(center)
    b = low(native)
    h = low(history)
    step = torch.arange(1,21,device=x.device,dtype=x.dtype)[None]*rate[:,None]
    fields = (last.expand_as(c),motion.expand_as(c),c-last,b-c,h-c,differences(c,last),
              differences(b,last)-differences(c,last))
    return torch.cat(((torch.cat(fields,dim=1)/UNIT).asinh(),
                      scalar_frame(step/20,rate,c.shape[-2:]),
                      scalar_frame(rate[:,None].expand(-1,20)/2,rate,c.shape[-2:])),dim=1)


def fields_at(field, idx):
    n,c,_,h,w = field.shape
    take = idx[:,None,:,:,None,None].expand(n,c,-1,-1,h,w)
    expanded = field.unsqueeze(3).expand(-1,-1,-1,idx.shape[-1],-1,-1)
    return expanded.gather(2,take).permute(0,2,3,1,4,5)


def frame_norm(f):
    return f.square().sum((-3,-2,-1),keepdim=True).sqrt()


def match_norm(value, scale):
    # A zero vector carries no signed direction. This also handles the zero-energy center.
    denom = frame_norm(value)
    return value*(scale/denom.clamp_min(1.e-10))


def message_fields(native, center, history_endpoint, history_spatial, rate, offset, arm):
    raw = low(native-center)
    hist = low(history_endpoint-history_spatial)
    t = torch.arange(20,device=native.device)[None,:,None]
    lag = native.new_tensor(LAGS,dtype=torch.long)
    wanted = t+lag[None,None,:]//rate[:,None,None].long()
    mask = wanted.ge(0)&wanted.lt(20)
    idx = wanted.clamp(0,19)
    true = fields_at(raw,idx) * mask[:,:,:,None,None,None]
    if arm=="aligned":
        value = true
    elif arm=="current":
        value = fields_at(raw,t.expand_as(idx))
    elif arm=="mismatched":
        # Wide offsets move a requested in-range frame away from its paired time in the same issue.
        wrong = (idx+offset[:,None,None])%20
        value = fields_at(raw,torch.where(lag.eq(0),t,wrong))
    elif arm=="history":
        value = fields_at(hist,idx)
    else:
        raise ValueError(arm)
    if arm!="aligned":
        match = match_norm(value,frame_norm(true))
        value = torch.where(lag[None,None,:,None,None,None].eq(0),true,match)
    value = value*mask[:,:,:,None,None,None]
    return value,mask


class InnovationReadout(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.width = width
        self.current = nn.Sequential(nn.Conv2d(16,width,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.messages = nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.SiLU(),
                                      nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.offset = nn.Sequential(nn.Linear(2,width),nn.Tanh())
        self.score = nn.Conv2d(width,1,1)
        self.mix = nn.Sequential(nn.Conv2d(2*width,width,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.out = nn.Conv2d(width,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, current, messages, mask, rate):
        n,t,k,c,h,w = messages.shape
        q = self.current(current.transpose(1,2).reshape(n*t,-1,h,w))
        signed = (messages/UNIT).asinh().reshape(n*t*k,c,h,w)
        v = self.messages(signed).reshape(n*t,k,self.width,h,w)
        clock = current.new_tensor(LAGS)[None,:,None].expand(n,-1,1)/4
        slots = torch.cat((clock, rate[:,None,None].expand(-1,k,1)/2),dim=-1)
        phase = self.offset(slots).repeat_interleave(t,dim=0)[...,None,None]
        v = v+phase
        rel = (v+q[:,None]).tanh().reshape(n*t*k,self.width,h,w)
        logits = self.score(rel).reshape(n*t,k,h,w)
        valid = mask.reshape(n*t,k,1,1)
        alpha = logits.masked_fill(~valid,torch.finfo(logits.dtype).min).softmax(dim=1)
        received = (v*alpha[:,:,None]).sum(1)
        state = self.mix(torch.cat((q,received),dim=1))
        delta = self.out(state).reshape(n,t,2,h,w).transpose(1,2)*UNIT
        return synthesize(delta),received
