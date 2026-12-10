"""Matched spatial residual heads over observed-prefix forecast tokens."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from build_issue import CUTS
from projected_phase import gather_order
from sequence_model import UNIT,differences,low,synthesize

ARMS=("signed","absolute","mispaired","observed","direct","convex")


def rate_field(rate, grid):
    return rate[:,None,None,None,None].expand(-1,1,20,*grid)/2


def query(x,anchor,history,native,rates):
    now=low(x[:,:,-1:])
    a,h,b=(low(t) for t in (anchor,history,native))
    da=differences(a,now)
    blocks=(now.expand_as(a),(now-low(x[:,:,-5:-4])).expand_as(a),a-now,h-a,b-a,da,
            differences(h,now)-da,differences(b,now)-da)
    time=torch.arange(1,21,dtype=x.dtype,device=x.device)[None]*rates[:,None]/20
    time=time[:,None,:,None,None].expand(-1,1,-1,*a.shape[-2:])
    return torch.cat(((torch.cat(blocks,dim=1)/UNIT).asinh(),time,rate_field(rates,a.shape[-2:])),dim=1)


def support(x, issued, rates):
    n=len(x)
    # Prefix origin is used to center the raw suffix and keys. The signed errors use each predictor separately.
    truth=torch.stack([x[:,:,cut:cut+4] for cut in CUTS],1)
    before=torch.stack([x[:,:,cut-1] for cut in CUTS],dim=1)
    early=torch.stack([x[:,:,cut-5] for cut in CUTS],dim=1)
    offsets=(issued-before[:,:,None,:,None]).permute(0,1,4,2,3,5,6).reshape(n,12,6,32,64)
    origins=before[:,:,None].expand(n,3,4,2,32,64).reshape(n,12,2,32,64)
    trends=(before-early)[:,:,None].expand(n,3,4,2,32,64).reshape(n,12,2,32,64)
    nframe=torch.arange(1,5,device=x.device,dtype=x.dtype).repeat(3)
    end=x.new_tensor(CUTS).repeat_interleave(4)
    time=rates[:,None]*(end[None]+nframe[None]-20)/20
    lead=rates[:,None]*nframe[None]/8
    # Build keys and evidence on the same low-band grid.
    core=(low(torch.cat((origins,trends,offsets),dim=2))/UNIT).asinh()
    plane=lambda field:field[:,:,None,None,None].expand(-1,-1,1,*core.shape[-2:])
    core=torch.cat((core,plane(time),plane(lead)),dim=2)
    err=truth[:,:,None]-issued[:,:,:2]
    err=low(err).permute(0,1,4,2,3,5,6).reshape(n,12,2,2,*core.shape[-2:])
    z=low(truth-before[:,:,:,None]).transpose(2,3)
    observed=z.reshape(n,12,1,2,*core.shape[-2:]).expand_as(err)
    permutation=gather_order(x)[:,:,None,None,None,None].expand_as(err)
    wrong=err.gather(1,permutation)
    target_norm=err.norm(dim=3,keepdim=True)
    wrong_norm=wrong.norm(dim=3,keepdim=True)
    wrong=torch.where(wrong_norm.gt(1e-12),wrong*target_norm/wrong_norm.clamp_min(1e-12),-err)
    assert torch.allclose(wrong.norm(dim=3),err.norm(dim=3),rtol=1e-5,atol=1e-6)
    def pack(v):
        encoded=(v/UNIT).asinh().flatten(2,3)
        return torch.cat((core,encoded),dim=2).contiguous()
    result=dict(signed=pack(err),absolute=pack(err.abs()),mispaired=pack(wrong),observed=pack(observed))
    return result, err


class ResidualHead(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.width=width
        self.query=nn.Sequential(nn.Conv2d(18,width,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.encoder=nn.Sequential(nn.Conv2d(16,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.mix=nn.Sequential(nn.Conv2d(2*width,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.output=nn.Conv2d(width,2,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, current, backtest, base, history, arm):
        n,ns,ch,h,w=backtest.shape
        q=self.query(current.transpose(1,2).reshape(n*20,-1,h,w))
        k=self.encoder(backtest.reshape(n*ns,ch,h,w)).reshape(n,ns,self.width,h,w)
        qseq=q.reshape(n,20,self.width,h,w)
        if arm=="direct":
            mixed=k.mean(1,keepdim=True).expand(-1,20,-1,-1,-1)
        else:
            attention=torch.einsum("ntchw,nkchw->ntkhw",qseq,k)/math.sqrt(self.width)
            weights=attention.softmax(2)
            mixed=torch.einsum("ntkhw,nkchw->ntchw",weights,k)
        hidden=self.mix(torch.cat((q,mixed.reshape(n*20,self.width,h,w)),dim=1))
        out=self.output(hidden)
        value=out.reshape(n,20,2,h,w).transpose(1,2)
        if arm=="convex":
            a=value.mean((3,4),keepdim=True).softmax(1)[:,1:2]
            point=base+a*(history-base)
        else:
            point=base+synthesize(value*UNIT)
        return point,hidden
