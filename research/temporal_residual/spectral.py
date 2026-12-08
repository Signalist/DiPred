"""Reduced-rank temporal regression in spatial Fourier coordinates.

For each frequency group, minimize the ridge-regularized physical remaining-error
loss. SVD in the input Gram metric orders output modes by recoverable target energy.
"""
from collections import namedtuple

import numpy as np
import torch
from .data import correction

Stats = namedtuple("Stats", "xx xy yy n")


def frequencies(device):
    fy, fx = torch.meshgrid(torch.fft.fftfreq(32, device=device),
                            torch.fft.rfftfreq(64, device=device), indexing="ij")
    edge = (fx == 0) | (fx == .5)
    self_conjugate = edge & ((fy == 0) | (fy == -.5))
    keep = ~edge | (fy > 0) | self_conjugate
    return fy[keep], fx[keep], keep, self_conjugate[keep]


def partition(kind, device):
    fy, fx, _, _ = frequencies(device)
    if kind == "individual":
        return torch.arange(len(fy), device=device)
    if kind == "blind":
        return torch.zeros_like(fy, dtype=torch.long)
    radius = (fx.square() + fy.square()).sqrt()
    shell = torch.bucketize(radius, radius.new_tensor([.08,.18,.33]))
    direction = ((torch.atan2(fy,fx)/np.pi + .5) * 4).long().clamp(0,3)
    group = 4*shell + direction
    if kind == "random":
        perm = torch.randperm(len(group), generator=torch.Generator().manual_seed(4501))
        return group[perm]
    if kind == "shell":
        return shell
    if kind != "directional":
        raise ValueError(kind)
    return group


def transform(z):
    keep = frequencies(z.device)[2]
    fourier = torch.fft.rfft2(z.flatten(1,2), norm="ortho")
    return fourier[:,:,keep].permute(2,0,1).contiguous()


def design(h,b,d):
    # No intercept or archive of spatial target means.
    anchor = h[:,:,-1:]
    return torch.cat([transform(h[:,:,:-1]-anchor),transform(b-anchor),transform(d)],dim=2)


def columns(view, device):
    all_cols = torch.arange(118,device=device)
    ranges = dict(all=(0,118), no_d=(0,78), history=(0,38), base=(38,78), d_only=(78,118), bd=(38,118))
    lo,hi = ranges[view]
    return all_cols[lo:hi]


@torch.no_grad()
def moments(panel, spec, batch=32):
    h,b,y,_ = panel
    sums = None
    for x,p,g in zip(h.split(batch),b.split(batch),y.split(batch)):
        d = correction(spec,x,p)
        a = design(x,p,d)
        u = transform(g-(p+d))
        # Complex128 accumulation preserves weak directions in the temporal Gram.
        au = torch.cat((a,u),dim=-1).to(torch.complex128)
        gram = au.mH @ au
        if sums is None:
            sums = gram
        else:
            sums += gram
    return Stats(sums[:,:118,:118],sums[:,:118,118:],sums[:,118:,118:],len(h))


def grouped(v,ids,weights):
    output = v.new_zeros(int(ids.max())+1,*v.shape[1:])
    return output.index_add_(0,ids, v * weights[:,None,None])


def coefficient(xx,xy,yy,lam,rank,mode):
    diag = xx.diagonal(dim1=-2,dim2=-1).real.clamp_min(0)
    floor = diag.amax(dim=1,keepdim=True).clamp_min(1e-18) * 1e-8
    penalized = xx + torch.diag_embed(lam * (diag + floor))
    chol = torch.linalg.cholesky(penalized)
    cross = torch.linalg.solve_triangular(chol,xy,upper=False)
    if rank and rank < xy.shape[-1]:
        moment = yy if mode=="energy" else cross.mH @ cross
        _, vec = torch.linalg.eigh(moment)
        top = vec[:,:,-rank:]
        cross = (cross @ top) @ top.mH
    return torch.linalg.solve_triangular(chol.mH,cross,upper=True)


def fit(stats,kind="directional",rank=8,lam=.02,view="all",mode="predictable"):
    device = stats.xx.device
    idx = columns(view,device)
    groups = partition(kind,device)
    special = frequencies(device)[3]
    mul = (~special).double()+1
    xx = grouped(stats.xx[:,idx][:,:,idx],groups,mul)
    xy = grouped(stats.xy[:,idx],groups,mul)
    yy = grouped(stats.yy,groups,mul)
    if kind == "blind":  # Ordinary real pointwise temporal convolution.
        xx,xy,yy = (v.real.contiguous() for v in (xx,xy,yy))
    w = coefficient(xx,xy,yy,lam,rank,mode).to(torch.complex64)
    return dict(w=w.cpu(),groups=groups.cpu(),view=view,rank=rank,lam=lam,kind=kind,mode=mode)


def fit_conv(stats, width=3, lam=.02):
    # Fourier-domain sufficient statistics solve exactly the circular spatial Conv2d.
    # The fitted coefficients are one real kernel shared across the grid.
    device = stats.xx.device
    fy,fx,_,special = frequencies(device)
    height,width = (width,width) if isinstance(width,int) else width
    offsets_y = torch.arange(height,device=device)-height//2
    offsets_x = torch.arange(width,device=device)-width//2
    dy,dx = torch.meshgrid(offsets_y,offsets_x,indexing="ij")
    phase = torch.exp(2j*np.pi*(fy.double()[:,None]*dy.flatten()+fx.double()[:,None]*dx.flatten()))
    mul = 1+(~special).double()
    blocks = (phase.conj()[:,:,None]*phase[:,None,:]*mul[:,None,None]).flatten(1)
    channels = stats.xx.shape[-1]
    xx = (blocks.T @ stats.xx.flatten(1)).real.view(height*width,height*width,channels,channels)
    xx = xx.transpose(1,2).reshape(height*width*channels,-1)
    xy = ((phase.conj()*mul[:,None]).T @ stats.xy.flatten(1)).real.reshape(xx.shape[0],40)
    w = coefficient(xx[None],xy[None],None,lam,0,"predictable")[0]
    return dict(kernel=w.reshape(height*width,channels,40).float().cpu(),kind="conv",width=width,height=height,view="all",lam=lam)


def expanded(model, device):
    fy,fx,_,special = frequencies(device)
    if model["kind"] == "conv":
        height,width = model.get("height",model["width"]),model["width"]
        dy,dx = torch.meshgrid(torch.arange(height,device=device)-height//2,
                               torch.arange(width,device=device)-width//2,indexing="ij")
        phase = torch.exp(2j*np.pi*(fy[:,None]*dy.flatten()+fx[:,None]*dx.flatten()))
        w = (phase @ model["kernel"].to(device,torch.complex64).flatten(1)).reshape(-1,118,40)
    else:
        w = model["w"].to(device)[model["groups"].to(device)]
    w[special] = torch.complex(w[special].real,torch.zeros_like(w[special].real))
    return w


def physical_mse(stats,model):
    idx = columns(model["view"],stats.xx.device)
    w = expanded(model,stats.xx.device).to(torch.complex128)
    xx,xy = stats.xx[:,idx][:,:,idx],stats.xy[:,idx]
    power = stats.yy.diagonal(dim1=-2,dim2=-1).sum(1).real
    power += (w.conj() * (xx @ w - 2*xy)).sum((1,2)).real
    mul = 1+(~frequencies(w.device)[3]).double()
    return float((power * mul).sum()/(stats.n*40*32*64))


class Decoder:
    def __init__(self,model,device="cuda"):
        self.w = expanded(model,device)
        self.idx = columns(model["view"],device)
        self.keep = frequencies(device)[2]

    def __call__(self,h,b,d):
        pred = (design(h,b,d)[:,:,self.idx] @ self.w).permute(1,2,0)
        spec = pred.new_zeros(len(h),40,32,33)
        spec[:,:,self.keep] = pred
        for k in (0,32):
            spec[:,:,17:,k] = spec[:,:,1:16,k].flip(2).conj()
        return torch.fft.irfft2(spec,s=(32,64),norm="ortho").reshape_as(b)
