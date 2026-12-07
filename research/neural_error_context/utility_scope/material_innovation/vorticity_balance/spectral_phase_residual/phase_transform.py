"""Real, patch-local temporal phase operations with exact spatial conjugacy."""
import torch

K=20
BANDS=((1,4),(4,7),(7,10))
SIZE=8


def patches(v):
    n,c,t,h,w=v.shape
    assert (c,t,h,w)==(2,K,32,64)
    return v.reshape(n,c,t,4,SIZE,8,SIZE).permute(0,3,5,1,2,4,6).contiguous()


def unpatch(a):
    n=a.shape[0]
    return a.permute(0,3,4,1,5,2,6).reshape(n,2,K,32,64).contiguous()


def spectrum(v):
    return torch.fft.fftn(patches(v),dim=(-3,-2,-1),norm="ortho")


def positive(spec):
    return spec[:,:,:,:,1:10]


def symmetry(pos):
    shape=pos.shape
    assert shape[-3:]==(9,SIZE,SIZE)
    spirals=(-torch.arange(SIZE,device=pos.device))%SIZE
    return pos.flip(-3).index_select(-2,spirals).index_select(-1,spirals).conj()


def from_positive(original,part):
    z=torch.cat((original[:,:,:,:,:1],part,original[:,:,:,:,10:11],symmetry(part)),dim=-3)
    result=torch.fft.ifftn(z,dim=(-3,-2,-1),norm="ortho")
    assert result.imag.abs().max()<1e-6
    return unpatch(result.real)


def relative(a,b):
    # One phase offset per mode, shared across both velocity components.
    score=(b*a.conj()).sum(3,keepdim=True)
    return torch.atan2(score.imag,score.real)


def rotate(c,theta):
    return c*torch.complex(theta.cos(),theta.sin())


def band_scores(x,fun):
    return torch.stack([fun(x[...,a-1:b-1,:,:]) for a,b in BANDS],dim=-1)


def extend(value):
    assert value.shape[-1]==3
    return value.repeat_interleave(3,dim=-1)[...,None,None]


def action(c,vary,coef,kind):
    start=positive(c)
    g=extend(coef).unsqueeze(3)
    if kind=="radial":
        part=start*(1+g*vary.abs()).clamp_min(0)
    else:
        part=rotate(start,g*vary)
    return from_positive(c,part)-from_positive(c,start)
