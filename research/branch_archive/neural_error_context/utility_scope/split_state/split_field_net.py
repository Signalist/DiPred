"""Matched spatial state and causal attention over issued forecast leads."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

ARMS = {
    "parallel_native": ("parallel", "native"),
    "one_native": ("one", "native"),
    "four_native": ("four", "native"),
    "parallel_history": ("parallel", "history"),
    "four_history": ("four", "history"),
}
WIDTH = 12


@dataclass
class Features:
    native: torch.Tensor
    history: torch.Tensor
    initial: torch.Tensor
    centre: torch.Tensor
    direction: torch.Tensor
    scale: torch.Tensor


def pool(x):
    return F.avg_pool3d(x, (1, 4, 4))


def difference(x):
    return x - torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)


def size(x):
    return x.square().sum((1, 3, 4), keepdim=True).sqrt()


@torch.no_grad()
def inputs(x, signed, rate, h, native, second, centre):
    x, signed, rate, h, native, second, centre = (v.cuda() for v in (x, signed, rate, h, native, second, centre))
    assert x.shape == h.shape == native.shape == second.shape == centre.shape
    assert x.shape[1:] == (2, 20, 32, 64) and signed.shape[1:] == (2, 4, 8, 16)
    scale = x.square().mean((1, 2, 3, 4), keepdim=True).sqrt().clamp_min(.003)
    raw = native - h
    alt = second - h
    norm = size(raw)
    alt_size = size(alt)
    unit = torch.zeros_like(alt)
    unit[:, 0] = 1 / (alt.shape[-2] * alt.shape[-1])**.5
    matched = torch.where(alt_size > 1e-10, alt/alt_size.clamp_min(1e-10), unit) * norm
    torch.testing.assert_close(size(matched), norm, rtol=6e-6, atol=3e-7)
    reference = pool(x[:, :, -1:])
    hcoarse, fcoarse = pool(h), pool(centre)
    levels = [hcoarse-reference, fcoarse-reference, difference(hcoarse), difference(fcoarse)]
    scores = [(a/scale).asinh() for a in levels]
    lead = torch.linspace(1/20, 1, 20, device=x.device, dtype=x.dtype).view(1,1,20,1,1)
    cadence = (rate.to(x.dtype) / 2).view(-1,1,1,1,1)
    shape = hcoarse[:, :1]
    common = torch.cat((*scores, lead.expand_as(shape), cadence.expand_as(shape)), dim=1)
    pre = torch.cat(((pool(x)/scale).asinh().flatten(1,2), (signed/scale).asinh().flatten(1,2)), dim=1)

    def features(v):
        d = pool(v)
        return torch.cat((common, (d/scale).asinh(), (difference(d)/scale).asinh()), dim=1)

    return Features(features(raw),features(matched),pre,centre,raw,scale)


class StateCorrector(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(14,width,(1,3,3),padding=(0,1,1)), nn.SiLU(),
                                     nn.Conv3d(width,width,1), nn.SiLU())
        self.observed = nn.Sequential(nn.Conv2d(48,width,3,padding=1), nn.SiLU(),
                                      nn.Conv2d(width,width,1), nn.Tanh())
        self.attention = nn.Conv3d(width,3*width,1)
        self.transition = nn.Conv2d(3*width,2*width,3,padding=1)
        self.decoder = nn.Sequential(nn.Conv3d(3*width,width,(1,3,3),padding=(0,1,1)), nn.SiLU(),
                                     nn.Conv3d(width,32,1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer("after", torch.ones((20,20),dtype=torch.bool).triu(1), persistent=False)

    def summary(self,x):
        q,k,v = self.attention(x).chunk(3,dim=1)
        scores = torch.einsum("bcthw,bcshw->btshw",q,k)/q.shape[1]**.5
        scores = scores.masked_fill(self.after[:x.shape[2], :x.shape[2]][None,:,:,None,None],float("-inf"))
        return torch.einsum("btshw,bcshw->bcthw",scores.softmax(dim=2),v)

    def advance(self,current,summary,previous):
        gate, proposal = self.transition(torch.cat((current,summary,previous),dim=1)).chunk(2,dim=1)
        return torch.lerp(previous,proposal.tanh(),gate.sigmoid())

    def dynamics(self,f,g,init,mode,intervention):
        if mode=="parallel":
            N,C,T,H,W=f.shape
            past=torch.cat((init[:,:,None],g[:,:,:-1]),dim=2)
            batch=lambda x:x.transpose(1,2).reshape(N*T,C,H,W)
            return self.advance(batch(f),batch(g),batch(past)).reshape(N,T,C,H,W).transpose(1,2)

        horizon=1 if mode=="one" else 4
        past=[init]
        states=[]
        for t in range(f.shape[2]):
            field=f[:,:,t]
            if intervention=="reset":
                prior=init
            elif len(past)==1:
                prior=past[-1]
            else:
                values=torch.stack(past,dim=2)
                weight=(values*field[:,:,None]).mean(dim=1,keepdim=True).softmax(dim=2)
                prior=(values*weight).sum(dim=2)
            if intervention=="detach" and t>0:
                prior=prior.detach()
            z=self.advance(field,g[:,:,t],prior)
            states.append(z)
            past=[*past,z][-horizon:]
        return torch.stack(states,dim=2)

    def forward(self,data,idx,arm,intervention="natural"):
        mode,origin=ARMS[arm]
        f=self.encoder(getattr(data,origin)[idx])
        g=self.summary(f)
        init=self.observed(data.initial[idx])
        state=self.dynamics(f,g,init,mode,intervention)
        v=self.decoder(torch.cat((f,g,state),dim=1))
        N,C,T,H,W=v.shape
        velocity=F.pixel_shuffle(v.transpose(1,2).reshape(N*T,C,H,W),4)
        delta=velocity.reshape(N,T,2,4*H,4*W).transpose(1,2)*data.scale[idx]
        return data.centre[idx]+delta,delta,state
