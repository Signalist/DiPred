"""An observed local two-component coordinate map for learned residuals."""

import torch
from torch.nn import functional as F

from crosslead_hidden import HiddenCrosslead
from local_context_operator import SCALE,pool
from regime_data import HISTORY
from terminal_inputs import terminal

ARMS=("matrix_physical","matrix_scalar","matrix_full","matrix_wrong_axes")
FLOOR=.02
SHRINK=.20


def observed_scale(x,rate):
    a=pool(x[:,:,1::2])
    b=pool(x[:,:,-10:])
    observed=torch.where((rate==1)[:,None,None,None,None],a,b)
    velocity=observed.diff(dim=2).double()
    # Noncentered second moments retain directional increments of a nearly steady local drift.
    gram=torch.einsum("nithw,njthw->nhwij",velocity,velocity)/velocity.shape[2]
    unit=torch.eye(2,device=gram.device,dtype=gram.dtype)
    radius=gram.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).unsqueeze(-1)
    regular=(1-SHRINK)*gram+(SHRINK*radius+FLOOR**2)*unit
    diag,axes=torch.linalg.eigh(regular.double())
    amp=diag.sqrt().float()
    assert amp.min()>=FLOOR-1e-8 and torch.isfinite(amp).all()
    return observed,amp,axes.float()


def local_map(amp,axes,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    isotropic=amp.square().mean(-1).sqrt()
    diagonal=amp
    if arm=="matrix_physical":
        diagonal=torch.full_like(amp,SCALE)
    elif arm=="matrix_scalar":
        diagonal=isotropic[...,None].expand_as(amp)
    elif arm=="matrix_wrong_axes":
        axes=axes.roll(shifts=(3,7),dims=(1,2))
    axes,diagonal=axes.double(),diagonal.double()
    if arm in ("matrix_physical","matrix_scalar"):
        forward=torch.diag_embed(diagonal)
        inverse=torch.diag_embed(diagonal.reciprocal())
    else:
        forward=(axes*diagonal.unsqueeze(-2))@axes.transpose(-1,-2)
        inverse=(axes*diagonal.reciprocal().unsqueeze(-2))@axes.transpose(-1,-2)
    dim=2
    target=torch.eye(dim,device=forward.device,dtype=forward.dtype).expand_as(forward)
    torch.testing.assert_close(forward@inverse,target,atol=4e-6,rtol=4e-6)
    return forward.float(),inverse.float()


def transform(vector,matrix):
    return torch.einsum("nhwij,njthw->nithw",matrix,vector)


@torch.no_grad()
def prepare(panel,captured,scales,arm):
    p=panel.data
    rate=torch.from_numpy(p["rows"].rate.to_numpy()).to(p["x"].device)
    x,amp,axes=observed_scale(p["x"],rate)
    spring,inv=local_map(amp,axes,arm)
    base=pool(panel.direct)
    native=pool(p["refs"]["native"])
    history=pool(p["refs"][HISTORY])
    last=x[:,:,-1:]
    def repeat(v):
        return v.expand_as(base)
    state=pool(panel.initial.unsqueeze(2))
    tubes=(repeat(last-x.mean(2,keepdim=True)),repeat(last-x[:,:,-2:-1]),repeat(last-x[:,:,-5:-4]),
           base-last,native-base,history-base,
           native.diff(dim=2,prepend=last),base.diff(dim=2,prepend=last),history.diff(dim=2,prepend=last),
           repeat(state))
    actual,hidden=captured
    final=torch.cat((actual[:,:3],native.unsqueeze(1)),dim=1)
    cues=[transform(v,inv).asinh() for v in (*tubes,*(v-base for v in final.unbind(1)))]
    index=torch.arange(1,21,device=rate.device,dtype=base.dtype)
    clock=rate.to(base.dtype)[:,None].expand(-1,20)
    seconds=(index[None]*clock)/20
    info=torch.stack((seconds,clock),dim=1)[...,None,None].expand(-1,-1,-1,8,16)
    strength=(amp/SCALE).log().permute(0,3,1,2)
    info=torch.cat((info,strength[:,:,None].expand(-1,-1,20,-1,-1)),dim=1)
    query=torch.cat((*cues,info),dim=1)
    assert query.shape[1]==32
    mean,spread=scales[-1]
    context=terminal(((hidden-mean)/spread).asinh())
    matrix=spring.permute(0,3,4,1,2).flatten(1,2)/SCALE
    dense=F.interpolate(matrix,size=(32,64),mode="bilinear",align_corners=True)
    decode=dense.unflatten(1,(2,2)).permute(0,3,4,1,2).contiguous()
    return query,context,decode


class MatrixReadout(HiddenCrosslead):
    def forward(self,query,packet,coordinates):
        correction,state,dependent=super().forward(query,packet)
        return transform(correction,coordinates),state,transform(dependent,coordinates)
