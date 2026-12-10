"""Read transfer-relevant local patch directions beyond the terminal velocity."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from observed_response import support_fields
from prepare_prefix_direction import common_observed

ARMS=("row_physical","center_hidden","null_hidden","null_residual","null_donor","null_signed","null_unsigned")
KINDS=("row","null","center")
WIDTH=32
UNIT=.10


def split_physics(x,row):
    shared=common_observed(x,row)
    base=F.avg_pool3d(shared,(1,4,4))
    low=(base[:,:,-1],base[:,:,-1]-base[:,:,-2],base[:,:,-1]-base.mean(2),
         base.diff(dim=2).square().mean(2).sqrt())
    return torch.cat(low,dim=1).div(UNIT).asinh()


def pca(x):
    fields=x.movedim(1,-1).flatten(0,2).double()
    mean=fields.mean(dim=0)
    cov=(fields-mean).mT@(fields-mean)/len(fields)
    eigen,vec=torch.linalg.eigh(cov)
    weights=vec[:,-WIDTH:]/eigen[-WIDTH:].clamp_min(.0009).sqrt()
    return mean.to(x),weights.to(x)


def encode(x,scale):
    bias,weights=scale
    return torch.einsum("nchw,ck->nkhw",x-bias[None,:,None,None],weights)


def feature_design(row,physical):
    return torch.cat((torch.ones_like(row[:,:1]),row,physical),dim=1)


def fit_coordinates(latent,physical):
    bases={key:pca(latent[key]) for key in KINDS}
    row=encode(latent["row"],bases["row"])
    null=encode(latent["null"],bases["null"])
    x=feature_design(row,physical).movedim(1,-1).flatten(0,2).double()
    y=null.movedim(1,-1).flatten(0,2).double()
    gram=x.mT@x
    lam=torch.eye(x.shape[-1],device=x.device,dtype=x.dtype)*(.035*len(x))
    lam[0,0]=0
    fit=torch.linalg.solve(gram+lam,x.mT@y).to(row)
    residual=null-torch.einsum("nchw,ck->nkhw",feature_design(row,physical),fit)
    rms=residual.square().mean((0,2,3)).sqrt().clamp_min(.05)
    return bases,fit,rms


def supported(prefix,x,rates):
    variants,_=support_fields(prefix,x,rates)
    return variants


def donor(field):
    shifted=field.flip(-1).roll(2,dims=-2)
    length=shifted.norm(dim=1,keepdim=True)
    norm=field.norm(dim=1,keepdim=True)
    resolved=shifted*(norm/length.clamp_min(1e-9))
    aligned=torch.roll(field,1,dims=1)
    resolved=torch.where(length>1e-9,resolved,aligned)
    torch.testing.assert_close(resolved.norm(dim=1),norm[:,0],rtol=3e-6,atol=2e-7)
    return resolved


@dataclass
class InputBatch:
    context: torch.Tensor
    features: dict
    support: dict
    anchor: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    def view(self,selection,arm):
        archive={"row_physical":"row","center_hidden":"center","null_hidden":"null",
                 "null_residual":"residual","null_donor":"donor","null_signed":"residual",
                 "null_unsigned":"residual"}
        signed={"null_signed":"response_signed","null_unsigned":"response_unsigned"}
        return (self.context[selection],self.features[archive[arm]][selection],
                self.support[signed.get(arm,"response_raw")][selection])


def make_input(x,rates,base,fine,native,stages,latent,fit,prefix):
    bases,weights,floor=fit
    physical=split_physics(x,rates)
    features={k:encode(latent[k],bases[k]) for k in KINDS}
    null=features["null"]-torch.einsum("nchw,ck->nkhw",feature_design(features["row"],physical),weights)
    residual=(null/floor[None,:,None,None]).asinh()
    covariates={k:v.asinh() for k,v in features.items()}
    covariates.update(residual=residual,donor=donor(residual))
    support=supported(prefix,x,rates)
    last=F.avg_pool3d(x[:,:,-1:],(1,4,4))
    raw=(F.avg_pool3d(fine,(1,4,4))-last,F.avg_pool3d(native-base,(1,4,4)),
         F.avg_pool3d(fine-base,(1,4,4)))
    velocities=torch.cat(raw,dim=1).div(UNIT).asinh()
    # The output-space comparator receives all four actual clean stage forecasts too.
    clean=((stages-last.unsqueeze(1))/UNIT).asinh().flatten(1,2)
    prior=physical.unsqueeze(2).expand(-1,-1,20,-1,-1)
    t=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]
    code=rates[:,None,None,None,None].expand(-1,1,20,*prior.shape[-2:])
    context=torch.cat((velocities,clean,prior,t*code/40,code/2),dim=1)
    assert context.shape[1:]==(24,20,8,16)
    return InputBatch(context,covariates,support,fine)


def stack(first,second):
    def combined(x,y):
        return {k:torch.cat((x[k],y[k])) for k in x}
    return InputBatch(torch.cat((first.context,second.context)),
                      combined(first.features,second.features),combined(first.support,second.support),
                      torch.cat((first.anchor,second.anchor)))


class PatchReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.current=nn.Sequential(nn.Conv3d(24,16,(3,3,3),padding=1),nn.SiLU(),
                                   nn.Conv3d(16,16,(3,1,1),padding=(3,0,0),dilation=(3,1,1)),nn.SiLU())
        self.patch=nn.Sequential(nn.Conv2d(WIDTH,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,12,1))
        self.measured=nn.Sequential(nn.Conv3d(10,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,12,1))
        self.look=nn.Conv3d(16,4,1)
        self.gate=nn.Conv3d(28,12,1)
        self.out=nn.Sequential(nn.Conv3d(36,14,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(14,2,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def process(self,current,embedded,support):
        q=self.current(current)
        keys,values=self.measured(support).split((4,8),dim=1)
        weights=(torch.einsum("ncthw,ncshw->ntshw",self.look(q),keys)*.5).softmax(dim=2)
        history=torch.einsum("ntshw,ncshw->ncthw",weights,values)
        patch=embedded*(1+self.gate(torch.cat((q,embedded),dim=1)).tanh())
        d=self.out(torch.cat((q,history,patch),dim=1))
        return UNIT*F.interpolate(d,size=(20,32,64),mode="trilinear",align_corners=False),history,patch

    def forward(self,current,field,support):
        z=self.patch(field).unsqueeze(2).expand(-1,-1,current.shape[2],-1,-1)
        return self.process(current,z,support)
