"""Learn phase and radial correction acts on the same frozen complex modes."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from phase_transform import band_scores,extend,from_positive,positive,relative,rotate,spectrum
from physical_inputs import support

ARMS=("native_phase","radial","shifted_phase","zero_native")


def centre_stats(a):
    return a.mean((3,4,5,6))


def frequency_features(c,d,theta):
    cross=d*c.conj()
    e=band_scores(c.abs().square(),centre_stats).clamp_min(1e-12)
    f=band_scores(d.abs().square(),centre_stats).clamp_min(1e-12)
    coh=band_scores(cross,centre_stats)/(e*f).sqrt()
    local_angle=band_scores(theta.abs(),centre_stats)
    values=(torch.log1p(10*e.sqrt()),torch.log1p(10*f.sqrt()),coh.real,coh.imag,coh.abs(),local_angle)
    return torch.stack(values,1).permute(0,1,4,2,3)


@torch.no_grad()
def inputs(x,h,native,history,r,helper):
    _,error,motion,clock=support(x,r,helper,True)
    extended=[]
    for z in (error,motion):
        parts=z.unflatten(2,(2,4))
        waves=(parts.mean(3),parts[:,:,:,3]-parts[:,:,:,0],parts.square().mean(3).sqrt())
        for v in waves:
            a=F.avg_pool3d(v,(1,4,4)).flatten(1,2)
            extended.append(a.unsqueeze(2).expand(-1,-1,3,-1,-1))
    rate=r.to(x.dtype)[:,None,None,None,None].expand(-1,1,3,4,8)
    bands=torch.tensor([2.,5.,8.],device=x.device)[None,None,:,None,None].expand(len(x),1,-1,4,8)
    delay=(bands/(r[:,None,None,None,None]*20*.02))*.1
    base=spectrum(h)
    c=positive(base)
    donor=positive(spectrum(native))
    historical=positive(spectrum(history))
    alpha=relative(c,donor)
    pure=relative(c,historical)
    z=torch.cat((*extended,rate,delay,frequency_features(c,donor,alpha)),dim=1)
    u=torch.cat((*extended,rate,delay,frequency_features(c,historical,pure)),dim=1)
    common={"native_phase":(z,base,alpha),"radial":(z,base,alpha),
            "shifted_phase":(z,base,alpha.roll((2,3),dims=(-2,-1))),"zero_native":(u,base,pure)}
    return common


class PhaseReadout(nn.Sequential):
    def __init__(self,dims):
        end=nn.Conv3d(12,1,1)
        nn.init.zeros_(end.weight)
        nn.init.zeros_(end.bias)
        super().__init__(nn.Conv3d(dims,12,3,padding=1),nn.SiLU(),end,nn.Tanh())


def apply(base,angle,gain,arm):
    c=positive(base)
    coef=extend(gain).unsqueeze(3)
    if arm=="radial":
        corrected=c*(1+coef*angle.abs().tanh())
    else:
        corrected=rotate(c,coef*angle)
    change=from_positive(torch.zeros_like(base),corrected-c)
    return change,corrected


def forward(m,values,arm):
    x,base,angle=values
    beta=m(x).squeeze(1).permute(0,2,3,1).contiguous()
    out,coeff=apply(base,angle,beta,arm)
    return out,beta,coeff
