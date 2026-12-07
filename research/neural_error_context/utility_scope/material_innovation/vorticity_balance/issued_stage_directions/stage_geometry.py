"""Build comparable rank-three directions from issued and historical velocities."""
from dataclasses import dataclass
from math import sqrt

import torch
from torch.nn import functional as F

from episode_model import UNIT,build_inputs,coarse,stack
from prepare_prefix_direction import common_observed

SOURCES=("stage_updates","terminal_modes","history_modes","stage_reversed")
RANK=3
DIM=32


def tiles(a):
    n,c,t,h,w=a.shape
    return a.reshape(n,c,t//4,4,h//2,2,w//2,2).permute(0,2,4,6,1,3,5,7).reshape(n,t//4,h//2,w//2,DIM)


def grid(a):
    n,t,h,w,k=a.shape
    assert k==DIM
    return a.reshape(n,t,h,w,2,4,2,2).permute(0,4,1,5,2,6,3,7).reshape(n,2,4*t,2*h,2*w)


def full(low):
    return low.repeat_interleave(4,dim=-2).repeat_interleave(4,dim=-1)


def columns(sequence):
    return torch.stack(tuple(tiles(x) for x in sequence),dim=-1).double()


def advance(q,prior):
    t=torch.cat((prior[:,:,-2:],q),dim=2)
    return t.diff(dim=2)[:,:,1:],t.diff(n=2,dim=2)


def covariance_space(A):
    mat=A.mT@A
    lam,vec=torch.linalg.eigh(mat)
    cutoff=torch.maximum(lam[...,-1:]*1e-6,lam.new_tensor(1e-10))
    open_axis=lam>cutoff
    orth=A@((vec*torch.where(open_axis,lam.clamp_min(1e-10).rsqrt(),0.)[...,None,:])@vec.mT)
    return orth,open_axis


def reverse_physical(x):
    return x.unflatten(2,(5,4)).flip(3).flatten(2,3)


@torch.no_grad()
def stage_basis(x,native,h,stages,anchor,*,derivative=None):
    b,v,c=(coarse(q) for q in (native,h,anchor))
    z=coarse(x)
    assert stages.shape==(len(x),4,2,20,8,16)
    rms=(stages[:,3]-b).square().mean((1,2,3,4)).sqrt()
    assert float(rms.max())<1e-3, rms.max()
    clean=torch.cat((stages[:,:3],b.unsqueeze(1)),dim=1)
    change=clean.diff(dim=1).unbind(1)
    if derivative is not None:
        change=derivative
    h1,h2=advance(v,z)
    b1,b2=advance(b,z)
    common,_=covariance_space(columns((c-v,v-z[:,:,-1:])))
    banks={
        "stage_updates":change,
        "terminal_modes":(b-v,b1,b2),
        "history_modes":(v-z.mean(dim=2,keepdim=True),h1,h2),
        "stage_reversed":tuple(reverse_physical(q) for q in change),
    }
    spaces,active={},[]
    for key,value in banks.items():
        d=columns(value)
        r=d-common@(common.mT@d)
        orth,keep=covariance_space(r)
        active.append(keep.all(dim=-1))
        spaces[key]=orth
    mask=torch.stack(active).all(dim=0)
    identity=torch.eye(RANK,device=x.device,dtype=torch.float64)
    if mask.any():
        for a in spaces.values():
            torch.testing.assert_close((a.mT@a)[mask],identity.expand(int(mask.sum()),3,3),atol=1e-7,rtol=1e-6)
            assert float((common[mask].mT@a[mask]).abs().max())<1e-7
    spaces={k:(v*mask[...,None,None]*sqrt(DIM)).to(x) for k,v in spaces.items()}
    return spaces,mask,rms


def reconstruct(bank,coef):
    return full(grid(torch.einsum("nthyka,nthya->nthyk",bank,coef)))


def coefficients(bank,error):
    vec=tiles(coarse(error))
    return torch.einsum("nthyka,nthyk->nthya",bank,vec)/DIM


@dataclass
class StageInputs:
    episode: object
    common: torch.Tensor
    banks: dict
    mask: torch.Tensor

    def __len__(self):
        return len(self.episode)

    @property
    def anchor(self):
        return self.episode.anchor

    def view(self,ix,bank):
        e=self.episode
        return e.current[ix],self.common[ix],e.history_features[ix],e.outcomes[ix],self.banks[bank][ix]


@torch.no_grad()
def build(x,r,anchor,b,h,clean,proxy,derivative=None):
    original=build_inputs(x,r,anchor,b,h,clean,proxy)
    motion=coarse(common_observed(x,r)).diff(dim=2).square().mean(dim=2,keepdim=True).sqrt().expand_as(coarse(b))
    d=coarse(x[:,:,-1:]).expand_as(coarse(b))
    final,strict,center=(coarse(q) for q in (b,h,anchor))
    extra=torch.cat((final-strict,center-strict,strict-d,motion),dim=1)
    basis,mask,_=stage_basis(x,b,h,clean,anchor,derivative=derivative)
    return StageInputs(original,(extra/UNIT).asinh(),basis,mask)


def stitch(a,b):
    return StageInputs(stack(a.episode,b.episode),torch.cat((a.common,b.common)),
                       {k:torch.cat((a.banks[k],b.banks[k])) for k in a.banks},torch.cat((a.mask,b.mask)))
