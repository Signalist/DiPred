"""Matched coarse and detail residual heads sharing all high-resolution input information."""

import torch
from torch import nn
from torch.nn import functional as F

from boundary_data import design
from local_corrector import expand, pool


RESOLUTION={
    "same_coarse":("coarse","aligned"),
    "detail_signed":("detail","aligned"),
    "detail_no_signed":("detail","no_signed"),
    "detail_permuted":("detail","permuted"),
    "detail_no_native":("detail","no_native"),
}


def grow(x,factor):
    return x.repeat_interleave(factor,dim=-2).repeat_interleave(factor,dim=-1)


def block_mean(x):
    return grow(F.avg_pool3d(x,(1,4,4)),4)


def permute_tiles(x):
    n,c,t,h,w=x.shape
    return x.reshape(n,c,t,h//4,4,w//4,4).roll((2,2),dims=(4,6)).reshape_as(x)


@torch.no_grad()
def detailed(record):
    fields,_,aux=record
    coarse,a,s=design(record)
    x,b,h=(fields[k].cuda() for k in ("x","b","h"))
    whole,short=(aux[k].cuda() for k in ("whole","short"))
    terminal=x[:,:,-1:]
    trend=terminal-x[:,:,-2:-1]
    recent=(x[:,:,16:20]-short[:,2]).mean(2,keepdim=True)
    groups=(terminal,trend,a-terminal,b-a,h-a,whole-a,recent)
    full=[v.expand(-1,-1,20,-1,-1) for v in groups]
    v=F.avg_pool3d(torch.cat(full,1)/s,(1,2,2))
    v=(v-block_mean(v)).asinh()
    assert v.shape[1]==14
    coarse=coarse["raw"]
    common=grow(coarse,4)
    shuffled=permute_tiles(v)
    torch.testing.assert_close(shuffled.square().sum((3,4)),v.square().sum((3,4)),atol=4e-6,rtol=4e-6)
    unsigned=v.clone()
    unsigned[:,12:14]=0
    no_native=v.clone()
    no_native[:,6:8]=0
    no_native_coarse=common.clone()
    no_native_coarse[:,9:11]=0
    q={"aligned":torch.cat((common,v),1),"no_signed":torch.cat((common,unsigned),1),
       "permuted":torch.cat((common,shuffled),1),"no_native":torch.cat((no_native_coarse,no_native),1)}
    assert all(a0.shape[1:]==(48,20,16,32) for a0 in q.values())
    return q,a,s


class ResolutionReadout(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv3d(48,width,(1,3,3),padding=(0,1,1)),nn.SiLU())
        self.temporal=nn.Sequential(nn.Conv3d(width,width,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.readout=nn.Conv3d(2*width,4,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,query,anchor,scale,mode):
        a=self.spatial(query)
        z=self.temporal(a)
        o=self.readout(torch.cat((a,z),dim=1))
        backbone=block_mean(o[:,:2])
        free=o[:,2:]
        detail=free-block_mean(free) if mode=="detail" else block_mean(free)
        return anchor+grow(backbone+detail,2)*scale,z
