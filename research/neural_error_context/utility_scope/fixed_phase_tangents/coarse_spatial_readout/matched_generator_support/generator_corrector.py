"""Matched support amplitude, direction and full spatial correction features."""

import torch
from torch import nn

from clock_support import common_history
from generator import CUTS, MODES, SHORT
from local_corrector import assemble, expand, pool


ARMS=("amplitude","motion","shifted_latest","latest","mean")
ANCHORS=("latest","mean","strong")


def _vectors(field):
    # Two spatial moments per actual nonoverlapping four-lead support.
    blocks=[]
    for value in field.unbind(1):
        avg=value.mean(2,keepdim=True)
        end=value[:, :, -1:]-value[:, :, :1]
        blocks.extend([pool(avg),pool(end)])
    return torch.stack(blocks,1)


def _unit(x):
    n=x.square().sum(2,keepdim=True).sqrt()
    return x/n.clamp_min(1e-7)


@torch.no_grad()
def observed_context(x, supports):
    target=torch.stack([x[:, :, j:j+SHORT] for j in CUTS],1)
    lookback=torch.stack([x[:, None, :, j-1:j] for j in CUTS],1).squeeze(2)
    signed={k:_vectors(target-supports[k]) for k in MODES}
    motion=_vectors(target-lookback)
    speed=pool(x.diff(dim=2).square().mean((1,2),keepdim=True)).sqrt()
    norms=torch.cat([v.square().sum(2).sqrt() for v in signed.values()],dim=1)
    amplitude=(norms/speed.clamp_min(.001)).log1p().clamp_max(7)
    oriented={k:_unit(v) for k,v in signed.items()}
    alt=oriented["latest"].roll((1,4),dims=(-2,-1))
    torch.testing.assert_close(alt.square().sum((2,4,5)),oriented["latest"].square().sum((2,4,5)),
                               rtol=2e-6,atol=3e-6)
    return amplitude,{"amplitude":torch.zeros_like(alt),"motion":_unit(motion),
                      "shifted_latest":alt,**oriented}


@torch.no_grad()
def features(x,native,history,reference,rate,aux,context):
    same=common_history(x,rate)
    zeros=x.new_zeros((len(x),8,1,*x.shape[-2:]))
    record=assemble(x,native,history,reference,rate,(same,zeros))
    s=record["scale"]
    raw_aux=[pool((aux[k]-reference)/s).asinh() for k in MODES]
    amplitude,orient=context
    common=torch.cat([record["query"],*raw_aux,amplitude.expand(-1,-1,20,-1,-1)],1)
    queries={k:torch.cat([common,orient[k].flatten(1,2).expand(-1,-1,20,-1,-1)],1) for k in ARMS}
    assert common.shape[1]==28 and all(f.shape[1]==36 for f in queries.values())
    return dict(query=queries,anchor=reference,scale=s)


class SupportResidual(nn.Module):
    def __init__(self,width=14):
        super().__init__()
        self.encode=nn.Sequential(nn.Conv3d(36,width,3,padding=1),nn.SiLU(),
                                  nn.Conv3d(width,width,3,padding=1),nn.SiLU())
        self.out=nn.Conv3d(width,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,query,anchor,scale):
        return anchor+expand(self.out(self.encode(query)))*scale


def select(p,arm,ix):
    return dict(query=p["query"][arm][ix],anchor=p["anchor"][ix],scale=p["scale"][ix])


@torch.no_grad()
def issue_head(model,p,arm):
    return torch.cat([model(**select(p,arm,slice(j,j+12))).cpu() for j in range(0,len(p["anchor"]),12)])
