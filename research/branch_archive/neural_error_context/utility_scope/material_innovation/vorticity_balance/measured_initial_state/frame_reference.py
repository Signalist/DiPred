"""Fit honest complete-window directional references on nested measured predictions."""

import torch
from torch.nn import functional as F

from regime_data import HISTORY


def fields(part,x,direct):
    h,n = (part["refs"][k] for k in (HISTORY,"native"))
    end=x[:,:,-1:]
    motion=end-x[:,:,-2:-1]
    increment=torch.diff(direct,dim=2)
    increment=torch.cat((increment,increment[:,:,-1:]),dim=2)
    return torch.stack((end-direct,n-h,motion.expand_as(direct),increment),dim=1)


def fit(axis,target,rate,centered=False):
    levels = []
    for r in (1,2):
        use=rate.eq(r)
        a=axis[use].double()
        e=target[use].double()
        if centered:
            a=a-a.mean(dim=3,keepdim=True)
            e=e-e.mean(dim=2,keepdim=True)
        mat=a.permute(3,0,2,4,5,1).reshape(20,-1,a.shape[1])
        y=e.permute(2,0,1,3,4).reshape(20,-1,1)
        gram=mat.transpose(-1,-2)@mat/mat.shape[1]
        mass=gram.diagonal(dim1=-1,dim2=-2).mean(dim=-1,keepdim=True).unsqueeze(-1)
        eye=torch.eye(a.shape[1],device=a.device,dtype=a.dtype)
        v=mat.transpose(-1,-2)@y/mat.shape[1]
        levels.append(torch.linalg.solve(gram+.02*mass*eye,v)[...,0].float())
    return torch.stack(levels)


def predict(axis,coef,rate,centered=False):
    a=axis-axis.mean(dim=3,keepdim=True) if centered else axis
    val=(a*coef[rate-1].permute(0,2,1)[:,:,None,:,None,None]).sum(dim=1)
    if centered:
        val=val-val.mean(dim=2,keepdim=True)
    return val


def rate_id(part,like):
    return torch.as_tensor(part["rows"].rate.to_numpy(),device=like.device)
