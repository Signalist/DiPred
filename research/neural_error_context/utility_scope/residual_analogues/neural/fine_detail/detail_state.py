"""Learn a spatial state and output only the six finest Haar coefficients."""

import torch
from torch import nn
from torch.nn import functional as F

from band_basis import join
from projected_phase import CUTS

BASE = "simple_refit"
ARMS = ("state_native","parallel_native","state_history","state_motion","state_mispaired")
WIDTH = 16
VELOCITY_UNIT = .05


def haar_pack(x):
    a,b,c,d=(x[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    return .5*torch.cat((a-b+c-d,a+b-c-d,a-b-c+d,a+b+c+d),dim=1)


def true_change(field, start):
    return field-torch.cat((start,field[:,:,:-1]),dim=2)


def encode_inputs(bank,name):
    x=bank["x"]
    p=bank[BASE]
    midpoint=.5*(p+bank["ordinary_logit"])
    query=bank["empirical" if name=="state_history" else "native"]
    aux=haar_pack(bank["support"])
    if name=="state_motion":
        motion=haar_pack(torch.cat([true_change(x[:,:,cut:cut+4],x[:,:,cut-1:cut]) for cut in CUTS],dim=2))
        aux=motion*aux.square().sum(1,keepdim=True).sqrt()/motion.square().sum(1,keepdim=True).clamp_min(1e-20).sqrt()
    if name=="state_mispaired":
        permutation=aux.unflatten(2,(3,4)).roll(2,dims=3).flatten(2,3)
        aux=permutation*aux.square().sum(1,keepdim=True).sqrt()/permutation.square().sum(1,keepdim=True).clamp_min(1e-20).sqrt()
    grouped=aux.unflatten(2,(len(CUTS),4))
    observed=haar_pack(x)[:,:,[3,7,11,15,19]]
    evidence=torch.cat((observed.flatten(1,2),grouped.mean(3).flatten(1,2),
                        (grouped[:,:,:,3]-grouped[:,:,:,0]).flatten(1,2)),dim=1)
    xlast=x[:,:,-1:]
    frames=torch.cat(tuple(haar_pack(v) for v in (midpoint,query-midpoint,true_change(midpoint,xlast),
                                                true_change(query,xlast)-true_change(midpoint,xlast))),dim=1)
    return (evidence/VELOCITY_UNIT).asinh(),(frames/VELOCITY_UNIT).asinh()


def physical(detail):
    return join((detail,torch.zeros_like(detail[:,:2])))


class DetailState(nn.Module):
    def __init__(self):
        super().__init__()
        self.observed=nn.Conv2d(88,WIDTH,3,padding=1)
        self.local=nn.Conv3d(32,WIDTH,(1,3,3),padding=(0,1,1))
        self.context=nn.Conv2d(WIDTH*20,WIDTH,1)
        self.state=nn.GRU(WIDTH,WIDTH,batch_first=True)
        self.mix=nn.Conv3d(3*WIDTH,WIDTH,(1,3,3),padding=(0,1,1))
        self.six=nn.Conv3d(WIDTH,6,1)
        nn.init.zeros_(self.six.weight)
        nn.init.zeros_(self.six.bias)

    def forward(self,evidence,frames,parallel=False):
        observed=F.silu(self.observed(evidence))
        local=F.silu(self.local(frames))
        packed=self.context(local.flatten(1,2))
        entry=(observed+packed).tanh()
        n,c,t,h,w=local.shape
        x=local.permute(0,3,4,2,1).reshape(-1,t,c)
        initial=entry.permute(0,2,3,1).reshape(1,-1,c).contiguous()
        if parallel:
            initial=initial.repeat_interleave(t,dim=1)
            state,_=self.state(x.reshape(-1,1,c),initial)
            state=state.reshape(n*h*w,t,c)
        else:
            state,_=self.state(x,initial)
        field=state.reshape(n,h,w,t,c).permute(0,4,3,1,2)
        proposal=self.six(F.silu(self.mix(torch.cat((field,local,observed[:,:,None].expand_as(local)),dim=1))))
        return proposal*VELOCITY_UNIT,field
