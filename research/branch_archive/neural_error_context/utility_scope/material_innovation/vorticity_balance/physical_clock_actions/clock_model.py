"""Condition learned residual experts on a causal estimate of the characteristic time."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from conditioned_model import Prepared
from episode_model import UNIT
from experts_model import ResidualExperts
from fine_query import pool
from fit_predictor_span import project
from residual_coordinates import previous_clock

ARMS = ("intrinsic_clock","labels_only_clock","mispaired_clock")
LEGAL = ("intrinsic_clock","labels_only_clock","honest_seconds","legacy_equivalent")


def observed_time(past, rate, dt):
    local = past - past.mean(dim=2,keepdim=True)
    kinetic = local.square().mean(dim=(1,2,3,4))
    change = past.diff(dim=2).square().mean(dim=(1,2,3,4))
    scales = ((kinetic+1e-10)/(change+1e-10)).sqrt().clamp(.6,8.)
    # The shared observed record skips every other observation only at rate one.
    return scales * dt * (3-rate.to(dt))


def lagged(fields, delta):
    n, _, t, _, _ = fields.shape
    lead = torch.arange(t,device=fields.device,dtype=fields.dtype)
    at = (lead[None]-delta[:,None]).clamp(0,t-1)
    a = at.floor().long()
    b = (a+1).clamp_max(t-1)
    w = (at-a.to(at)).view(n,1,t,1,1)
    expanded = lambda k: k[:,None,:,None,None].expand_as(fields)
    first,second = (fields.gather(2,expanded(k)) for k in (a,b))
    return first + w*(second-first)


@dataclass
class ClockPacket:
    base: Prepared
    dt: torch.Tensor
    scale: torch.Tensor
    reference: float

    def __len__(self):
        return len(self.base)

    def timing(self, i, arm):
        current = self.dt[i]
        effective = .02*self.base.fine.data.rates[i]
        if arm == "legacy_equivalent":
            return effective, .04/effective
        if arm == "honest_seconds":
            return current, .04/current
        indices = self.base.donors[i] if arm=="mispaired_clock" else i
        dilation = (self.scale[indices]/self.reference).clamp(.35,3.)
        elapsed = current/dilation
        advance = .04/current if arm=="labels_only_clock" else .04/elapsed
        return elapsed,advance


def timed_inputs(q, base, elapsed, advance):
    t = q.shape[2]
    s = torch.arange(1,t+1,device=q.device,dtype=q.dtype)[None] * elapsed[:,None]
    times = torch.stack((s/.4,(-s/.08).exp()),dim=1)
    markers = times[:,:,:,None,None].expand(-1,-1,-1,*q.shape[-2:])
    v = pool(base)
    d = (v-lagged(v,advance))/UNIT
    return torch.cat((q[:,:10],markers,q[:,12:18],d.asinh()),dim=1)


class ClockExperts(ResidualExperts):
    def forward(self, item, i, arm):
        pack = item.base
        q,s,r,v,d = pack.fine.reading(i,0,"pooled_free")
        elapsed,offset = item.timing(i,arm)
        q = timed_inputs(q,v,elapsed,offset)
        fields = []
        for expert in self.experts:
            x = expert.query(q)
            previous = lagged(x,offset)
            y = expert.past(s).unsqueeze(2).expand(-1,-1,x.shape[2],-1,-1)
            features = expert.join(torch.cat((x,previous,y),dim=1))
            fields.append(UNIT*F.interpolate(expert.readout(features),size=(20,32,64),mode="trilinear",align_corners=False))
        condition = pack.context(i,"conditioned")
        a = self.mixer(condition).sigmoid()
        choice = a[:,None,:,None,None]
        gain = 1.5*(5*self.gains).tanh()
        vector = choice*gain[0]*fields[0] + (1-choice)*gain[1]*fields[1]
        line = pack.fine.native[i]-pack.fine.centers[i,1]
        delta = project(vector,d,line)
        return v+delta,delta,a


@torch.inference_mode()
def predict(model, item, arm):
    i = torch.arange(len(item),device=item.dt.device)
    rows = [model(item,ix,arm) for ix in i.split(8)]
    return tuple(torch.cat(parts) for parts in zip(*rows))


def sanity(item):
    i = torch.arange(min(4,len(item)),device=item.dt.device)
    q,_,r,v,_ = item.base.fine.reading(i,0,"pooled_free")
    dt,lag = item.timing(i,"legacy_equivalent")
    torch.testing.assert_close(lagged(q,lag),previous_clock(q,r),atol=1e-8,rtol=1e-7)
    rebuilt = timed_inputs(q,v,dt,lag)
    torch.testing.assert_close(rebuilt,q,atol=2e-7,rtol=2e-6)
