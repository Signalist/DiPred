"""Estimate observed pixel shifts and propagate a small signed phase state."""

import torch
from torch import nn
from torch.nn import functional as F

from phase_basis import coordinates, limit, smooth_gradient

ARMS = ("signed_state","shifted_state","unsigned_state","empty_state")
STEPS = (60,180,360)
CUTS = (8,12,16)


def envelope(x):
    h,w = x.shape[-2:]
    a = torch.cos(torch.linspace(0,torch.pi,h,device=x.device))[:,None]
    b = torch.cos(torch.linspace(0,torch.pi,w,device=x.device))[None,:]
    return torch.stack((torch.ones_like(a*b),a.expand(h,w),b.expand(h,w),a*b),0)


def tangents(x):
    weights = envelope(x)[None,:,None,None]
    dx,dy = (smooth_gradient(x,j) for j in (-1,-2))
    return torch.cat((dx[:,None]*weights,dy[:,None]*weights),1)


@torch.inference_mode()
def support_response(x,helper):
    storage = {k:[] for k in ARMS}
    for cut in CUTS:
        prefix = x[:,:,:cut].contiguous()
        pred,_ = helper.forecasts(prefix)
        active = pred-prefix.mean(2,keepdim=True)
        err = x[:,:,cut:cut+4]-pred
        g = tangents(active).flatten(2).transpose(1,2)
        m = g.transpose(1,2)@g/g.shape[1]
        size = m.diagonal(dim1=1,dim2=2).mean(1)
        ridge = (size*.20+1e-11)[:,None,None]*torch.eye(g.shape[-1],device=x.device)
        relative = (m.diagonal(dim1=1,dim2=2)/(size[:,None]+1e-11)).sqrt()
        controls = {
            "signed_state":err,
            "shifted_state":err.roll((err.shape[-2]//4,err.shape[-1]//2),dims=(-2,-1)),
            "unsigned_state":err.abs(),
            "empty_state":torch.zeros_like(err),
        }
        for k,r in controls.items():
            rhs = (g.transpose(1,2)@r.flatten(1).unsqueeze(-1))/g.shape[1]
            shift = torch.linalg.solve(m+ridge,rhs).squeeze(-1)
            # All arms retain the tangent identifiability and the same physical input.
            storage[k].append(torch.cat((shift.clamp(-4,4)/4,relative),1))
    return {k:torch.stack(s,dim=1) for k,s in storage.items()}


def spatial_jacobian(q,base,scale):
    fluct = base-base.mean(2,keepdim=True)
    fields = tangents(fluct/scale)
    return torch.stack([coordinates(q,fields[:,i]) for i in range(fields.shape[1])],-1)


class PhaseState(nn.Module):
    def __init__(self,nquery):
        super().__init__()
        hidden = 20
        self.support = nn.GRU(16,hidden,batch_first=True)
        self.input = nn.Linear(nquery,hidden)
        self.state = nn.GRUCell(hidden,hidden)
        self.output = nn.Linear(2*hidden,8)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,observed,query,jac,budget):
        _,h = self.support(observed)
        h = h[0]
        now = F.silu(self.input(query))
        shifts,variances = [],[]
        for x in now.unbind(1):
            h = self.state(x,h)
            variances.append(h.var(unbiased=False))
            shifts.append(3*self.output(torch.cat((h,x),dim=1)).tanh())
        displacement = torch.stack(shifts,1)
        coef = (jac@displacement.unsqueeze(-1)).squeeze(-1)
        return limit(coef,budget),torch.stack(variances).mean()
