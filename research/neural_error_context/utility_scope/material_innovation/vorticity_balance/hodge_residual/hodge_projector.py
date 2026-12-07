"""An orthogonal, nonperiodic finite-grid gradient projection."""
import math
from functools import lru_cache

import torch
from torch.nn import functional as F


def metric(field,spacing):
    assert field.ndim==5 and field.shape[1]==2 and spacing.shape==(len(field),2)
    return (spacing[:,0]/spacing[:,1]).view(-1,1,1,1).to(field)


def adjoint(z,hy):
    u,v=z.unbind(1)
    u=u[...,:-1]
    v=v[...,:-1,:]
    return F.pad(u,(1,0))-F.pad(u,(0,1))+hy*(F.pad(v,(0,0,1,0))-F.pad(v,(0,0,0,1)))


def gradient(phi,hy):
    dx=F.pad(phi.diff(dim=-1),(0,1))
    dy=F.pad(phi.diff(dim=-2),(0,0,0,1))*hy
    return torch.stack((dx,dy),1)


@lru_cache(maxsize=12)
def cosine_basis(n,device,dtype):
    z=torch.arange(n,device=device,dtype=torch.float64)
    basis=torch.cos((math.pi/n)*z[:,None]*(z[None,:]+.5))*math.sqrt(2/n)
    basis[0]*=math.sqrt(.5)
    return basis.to(dtype),(4*torch.sin((math.pi/(2*n))*z).square()).to(dtype)


def bounded(field,spacing):
    ratio=metric(field,spacing)
    h,w=field.shape[-2:]
    q=adjoint(field,ratio)
    y,ky=cosine_basis(h,field.device,field.dtype)
    x,kx=cosine_basis(w,field.device,field.dtype)
    eigen=kx[None,:]+ratio.square()*ky[:,None]
    inv=torch.where(eigen>0,eigen.clamp_min(1e-12).reciprocal(),0.)
    weight=(y@q@x.T)*inv
    phi=y.T@weight@x
    return gradient(phi,ratio)


def periodic(field,spacing):
    h,w=field.shape[-2:]
    ratio=metric(field,spacing)
    x=torch.fft.fftfreq(w,device=field.device,dtype=field.dtype)
    y=torch.fft.fftfreq(h,device=field.device,dtype=field.dtype)
    px,py=2*math.pi*x,2*math.pi*y
    wx=torch.complex(px.cos()-1,px.sin())[None,None,None,:]
    wy=torch.complex(py.cos()-1,py.sin())[None,None,:,None]*ratio
    a,b=torch.fft.fft2(field).unbind(1)
    energy=wx.abs().square()+wy.abs().square()
    phi=torch.where(energy>1e-15,(wx.conj()*a+wy.conj()*b)/energy.clamp_min(1e-15),0j)
    return torch.fft.ifft2(torch.stack((wx*phi,wy*phi),1)).real


def quarter_turn(z,sign=1):
    u,v=z.unbind(1)
    return torch.stack((-sign*v,sign*u),1)


def rotate_axes(z,sign=1):
    return (z+quarter_turn(z,sign))*math.sqrt(.5)


def part(field,spacing,arm):
    if arm=="direct":
        return field
    if arm=="rotated":
        vectors=rotate_axes(field)
        return rotate_axes(vectors-bounded(vectors,spacing),-1)
    g=bounded(field,spacing)
    return g if arm=="gradient" else field-g
