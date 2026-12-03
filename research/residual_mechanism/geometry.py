"""Physical tangent projection and a fit-only test of local motion observability."""
import argparse
import time
import torch
from torch.nn import functional as F
from .train import OUT, setup
from research.dy_state.common import dataset
from research.dy_residual.data import normalization, save_json, digest


def tiles(x):
    n,c,t,h,w=x.shape
    return x.reshape(n,c,t//4,4,h//4,4,w//4,4).permute(0,2,4,6,1,3,5,7).reshape(n,t//4,h//4,w//4,-1)


def tangent(b):
    return torch.stack([tiles(v) for v in torch.gradient(b,dim=(-2,-1))],dim=-1)


def gram(g):
    return g.transpose(-1,-2)@g


def project(g, target, regularized=False):
    a=gram(g)
    rhs=g.transpose(-1,-2)@target.unsqueeze(-1)
    if regularized:
        # Local apparent-motion descriptor. Trace damping avoids singular patches.
        trace=a.diagonal(dim1=-2,dim2=-1).sum(-1)
        ridge=(.05*trace+1e-8)[...,None,None]*torch.eye(2,dtype=a.dtype,device=a.device)
        return torch.linalg.solve(a+ridge,rhs).squeeze(-1)
    return (torch.linalg.pinv(a,hermitian=True,rcond=1e-10)@rhs).squeeze(-1)


def feature(h,b):
    g=tangent(b)
    bg=project(g,tiles(b-torch.cat((h[:,:,-1:],b[:,:,:-1]),2)),True)
    # Last four observed time increments, repeated as a descriptor at each future block.
    hist=h[:,:,-4:].repeat(1,1,5,1,1)
    increment=h.diff(dim=2)[:,:,-4:].repeat(1,1,5,1,1)
    hg=project(tangent(hist),tiles(increment),True)
    dep=project(g,tiles(h[:,:,-1:]-b),True)
    t=torch.arange(1,6,device=b.device,dtype=b.dtype).view(1,5,1,1,1)/5
    t=t.expand_as(bg[...,:1])
    return torch.cat((torch.ones_like(t),t,hg,bg,dep,t*hg,t*bg,t*dep),dim=-1),g


def condition(features,weight):
    return features@weight


def field(coef,b):
    coeff=F.interpolate(coef.permute(0,4,1,2,3),size=b.shape[-3:],mode="nearest")
    dy,dx=torch.gradient(b,dim=(-2,-1))
    return coeff[:,:1]*dy+coeff[:,1:]*dx


def warp(coef,b):
    # Independent nonlinear displacement audit using the same fitted coordinate offsets.
    n,c,t,h,w=b.shape
    y,x=torch.meshgrid(torch.linspace(-1,1,h,device=b.device,dtype=b.dtype),
                       torch.linspace(-1,1,w,device=b.device,dtype=b.dtype),indexing="ij")
    delta=F.interpolate(coef.permute(0,4,1,2,3),size=(t,h,w),mode="nearest")
    grid=torch.stack((x+delta[:,1]*2/(w-1),y+delta[:,0]*2/(h-1)),dim=-1)
    z=F.grid_sample(b.transpose(1,2).flatten(0,1),grid.flatten(0,1),
                    mode="bilinear",padding_mode="border",align_corners=True)
    return z.reshape(n,t,c,h,w).transpose(1,2)-b


def fit(protocol):
    (h,b,y),cases=dataset(protocol,"fit")
    _,scale=normalization(h,y)
    dim=14
    assert len(set(c["file"] for c in cases)) in (23,41)
    receipt={}
    for objective in ("physical","standard"):
        tick=time.perf_counter()
        a=torch.zeros(dim,2,dim,2,dtype=torch.double)
        v=torch.zeros(dim,2,dtype=torch.double)
        for hh,bb,yy in zip(h.split(2),b.split(2),y.split(2)):
            feats,g=feature(hh.double(),bb.double())
            err=(yy-bb).double()
            if objective=="standard":
                w=tiles(torch.ones_like(err)*scale.min()/scale)
                g=g*w[...,None]
                err=err*scale.min()/scale
            gg=gram(g)
            de=(g.transpose(-1,-2)@tiles(err).unsqueeze(-1)).squeeze(-1)
            f=feats.reshape(-1,dim)
            for i in range(2):
                for j in range(2):
                    a[:,i,:,j]+=f.T@(f*gg[...,i,j].reshape(-1,1))
            v+=f.T@de.reshape(-1,2)
        for name,size in (("Motion",dim),("LeadOnly",2)):
            normal=a[:size,:,:size,:].reshape(size*2,size*2)
            # One fixed relative penalty in standardized design coordinates.
            ridge=.001*normal.diag().clamp_min(1e-12)
            weights=torch.linalg.solve(normal+ridge.diag(),v[:size].reshape(-1)).reshape(size,2)
            path=OUT/protocol/f"{name}-{objective}.pt"
            torch.save(weights,path)
            receipt[path.stem]=dict(parameters=weights.numel(),windows=len(h),seconds=time.perf_counter()-tick,
                                    sha256=digest(path),regularization=.001)
    save_json(OUT/protocol/"motion-fit.json",receipt)
    print("estimated conditional tangent coefficients",protocol,receipt,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("protocol",choices=["cross","same"])
    args=p.parse_args()
    setup()
    fit(args.protocol)
