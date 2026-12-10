"""Source/history-defined orthogonal projections in physical velocity coordinates."""
import torch

from episode_model import coarse
from prepare_prefix_direction import common_observed
from stage_geometry import full

RANK=3
SITES=32
DIM=8


def sites(u):
    n,c,t,h,w=u.shape
    assert (c,h,w)==(2,8,16)
    return u.reshape(n,2,t,4,2,8,2).permute(0,3,5,2,1,4,6).reshape(n,SITES,t,DIM)


def grid(v):
    n,s,t,d=v.shape
    assert (s,d)==(SITES,DIM)
    return v.reshape(n,4,8,t,2,2,2).permute(0,4,3,1,5,2,6).reshape(n,2,t,8,16)


def motion(u):
    return u-u.mean(dim=2,keepdim=True)


def frames(c):
    v=sites(coarse(c)).double().diff(dim=2)
    a=v.mT@v
    return a/a.diagonal(dim1=-2,dim2=-1).sum(dim=-1).clamp_min(1e-16)[...,None,None]


def source_covariance(parts):
    count=sum(len(w) for _,w in parts)
    assert count>0
    covariance,norm=None,0.
    for c,w in parts:
        f=frames(c)
        fw=w.to(f)
        value=(f*fw[:,None,None,None]).sum(dim=0)
        covariance=value if covariance is None else covariance+value
        norm=norm+fw.sum()
    return covariance/norm


def geometry(c,prior,mode="local"):
    # The same ten physical past samples define the same maps for both clocks.
    if mode=="source":
        raw=prior[None].expand(len(c),-1,-1,-1)
    else:
        raw=.5*frames(c)+.5*prior
        if mode=="shifted":
            raw=raw.reshape(len(c),4,8,DIM,DIM).roll(2,2).flatten(1,2)
    value,q=torch.linalg.eigh(raw)
    return q[...,-RANK:],value


def project(v,q):
    return (v@q)@q.mT


def components(x,q):
    low=coarse(x).double()
    z=sites(low)
    a=project(z,q)
    b=z-a
    common,novel=full(grid(a)),full(grid(b))
    fine=x.double()-full(low)
    return common.to(x),novel.to(x),fine.to(x)


def inputs(panel,ids):
    x=panel.data["x"][ids]
    r=x.new_tensor(panel.data["rows"].iloc[ids].rate.to_numpy())
    return x,r,common_observed(x,r)


def power(x):
    return x.square().mean(dim=(-1,-2))


def equal_directions(fields):
    low={k:sites(coarse(v)).double() for k,v in fields.items()}
    raw={k:power(v).sqrt() for k,v in low.items()}
    active=torch.stack([p>1e-8 for p in raw.values()]).all(0)
    size=raw["history_outside"]*active
    aligned={k:v*(size/raw[k].clamp_min(1e-9))[...,None,None] for k,v in low.items()}
    sample=power(aligned["history_outside"])
    for v in aligned.values():
        torch.testing.assert_close(power(v),sample,atol=1e-12,rtol=1e-8)
    return aligned


def reconstruct(u,template):
    return full(grid(u)).to(template)
