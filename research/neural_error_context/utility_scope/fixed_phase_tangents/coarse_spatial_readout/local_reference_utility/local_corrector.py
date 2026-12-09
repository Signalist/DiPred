"""Forecast pair descriptors and matched trainable local corrections."""

import torch
from torch import nn
from torch.nn import functional as F

from clock_support import common_history, prepare


BLOCK=8
MODES=("local_raw","local_signed","parallel_direct","projected_residual")


def pool(x):
    return F.avg_pool3d(x,(1,BLOCK,BLOCK))


def expand(x):
    return x.repeat_interleave(BLOCK,dim=-2).repeat_interleave(BLOCK,dim=-1)


def projection(vector,direction):
    """Remove the local inner product with forecast disagreement at each lead."""
    cross=pool((vector*direction).sum(1,keepdim=True))
    size=pool(direction.square().sum(1,keepdim=True))
    amplitude=torch.where(size>1e-8,cross/size.clamp_min(1e-8),torch.zeros_like(size))
    return vector-expand(amplitude)*direction


@torch.no_grad()
def observed_features(x,rate,helper):
    return common_history(x,rate),prepare(x,rate,helper)[0]


@torch.no_grad()
def assemble(obs,native,history,anchor,rate,context):
    x,signed=context
    s=obs.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.003)
    d=anchor-history
    old=x[:,:,-1:]
    # Matched 0.04 s observations; every condition sees identical observed information.
    dynamic=(x[:,:,1:]-x[:,:,:-1]).square().mean((1,2),keepdim=True).sqrt()
    u=old-x.mean(2,keepdim=True)
    trend=old-x[:,:,-2:-1]
    seam_a=anchor-old
    seam_h=history-old
    now=lambda a: pool(a/s).expand(-1,-1,20,-1,-1)
    lead=torch.arange(1,21,device=obs.device,dtype=obs.dtype)[None,None,:,None,None]/20
    cadence=rate.to(obs.dtype)[:,None,None,None,None]/2
    grid=pool(seam_a[:,:1])
    e=pool((d/s).square().mean(1,keepdim=True)).sqrt()
    physical=(now(u),now(trend),now(dynamic),now(seam_a),now(seam_h),now(native-anchor),now(d),e,
              lead.expand_as(grid),cadence.expand_as(grid))
    geometric=torch.cat(physical,dim=1).asinh()
    error=now(signed).asinh()
    assert geometric.shape[1]==16 and error.shape[1]==8
    return dict(query=geometric,backtest=error,anchor=anchor,history=history,scale=s)


class LocalCorrector(nn.Module):
    def __init__(self,mode,width=14):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.encode=nn.Sequential(nn.Conv3d(24,width,(3,3,3),padding=1),nn.SiLU(),
                                  nn.Conv3d(width,width,(3,3,3),padding=1),nn.SiLU())
        self.output=nn.Conv3d(width,3,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,query,backtest,anchor,history,scale):
        support=torch.zeros_like(backtest) if self.mode=="local_raw" else backtest
        u=self.output(self.encode(torch.cat((query,support),dim=1)))
        d=(anchor-history)/scale
        if self.mode in ("local_raw","local_signed"):
            gate=expand(u.mean(1,keepdim=True).sigmoid())
            return history+gate*d*scale
        free=expand(u[:,:2])*(2*expand(u[:,2:].sigmoid()))
        if self.mode=="projected_residual":
            free=projection(expand(u[:,:2]),d)+expand(u[:,2:].tanh())*d
        return anchor+free*scale
