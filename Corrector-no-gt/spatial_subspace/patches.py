"""Orthogonal projection of a per-frame joint u/v patch matrix; no temporal PCA."""
import numpy as np
import torch

K=4
P=4
MIN_ENERGY=(.012*1e-4)**2
MIN_GAP=1e-5


def patches(v):
    n,c,t,y,x=v.shape
    return v.reshape(n,c,t,y//P,P,x//P,P).permute(0,2,1,4,6,3,5).reshape(n,t,c*P*P,-1)


def field(m):
    n,t,d,l=m.shape
    return m.reshape(n,t,2,P,P,8,16).permute(0,2,1,5,3,6,4).reshape(n,2,t,32,64)


def decompose(g):
    a=g.detach().double().cpu().numpy()
    val,vec=np.linalg.eigh(a)
    return (torch.from_numpy(val.copy()).to(g),torch.from_numpy(vec.copy()).to(g))


def spectral(m):
    g=(m@m.transpose(-1,-2))/m.size(-1)
    vals,vec=decompose(g)
    return vals.clamp_min(0),vec


def diagnostics(v,k):
    top=v[...,-1].clamp_min(1e-24)
    total=v.sum(-1)
    gap=(v[...,-k]-v[...,-k-1])/top
    valid=(total/v.size(-1)>MIN_ENERGY)&(gap>MIN_GAP)
    prob=v/total[...,None].clamp_min(1e-24)
    effective=(-prob*prob.clamp_min(1e-24).log()).sum(-1).exp()
    return valid,gap,effective


class Projector(torch.autograd.Function):
    @staticmethod
    def forward(ctx,g,k):
        vals,v=decompose(g)
        q=v[...,-k:]
        valid,gap,rank=diagnostics(vals.clamp_min(0),k)
        ctx.save_for_backward(vals,v,valid)
        ctx.k=k
        ctx.mark_non_differentiable(valid,gap,rank)
        return q@q.transpose(-1,-2),valid,gap,rank

    @staticmethod
    def backward(ctx,dp,*unused):
        w,u,valid=ctx.saved_tensors
        k=ctx.k
        q,other=u[...,-k:],u[...,:-k]
        gap=w[...,None,-k:]-w[...,:-k,None]
        # Only denominators between the kept and discarded spaces occur.
        gap=torch.where(valid[...,None,None],gap,torch.ones_like(gap))
        sym=(dp+dp.transpose(-1,-2))*.5
        cross=(other.transpose(-1,-2)@sym@q)/gap
        part=other@cross@q.transpose(-1,-2)
        return (part+part.transpose(-1,-2))*valid[...,None,None],None


def proj(v):
    m=patches(v)
    return Projector.apply((m@m.transpose(-1,-2))/m.size(-1),K)


def overlap(q,s):
    return (q.transpose(-1,-2)@s).square().sum((-2,-1))/q.size(-1)
