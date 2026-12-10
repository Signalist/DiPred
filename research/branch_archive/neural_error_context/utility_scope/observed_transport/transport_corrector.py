"""Read legal, local candidate transport features to predict physical velocity."""

import torch
from torch import nn
from torch.nn import functional as F

from dense_hindcast import DenseHead, design, sample_scale
from probe_transport import kinematic, predict, solve, tiles
from utility_model import ANCHORS


ARMS = ("transport_aligned","transport_displaced","vorticity_motion")


def unpatch(value, t):
    n = len(value)
    return value.reshape(n,4,4,t,7,15).permute(0,3,1,4,2,5).reshape(n,t,28,60)


@torch.no_grad()
def cues(x, h, combo, q, arm, scale):
    rates, coeffs = kinematic(x[:,:,:16])
    motion = rates.square().mean((1,2,3)).sqrt().clamp_min(scale*.0001)
    displaced = arm=="transport_displaced"
    if arm!="vorticity_motion":
        beta = solve(rates,coeffs.roll((7,15),(2,3)) if displaced else coeffs)
    features = []
    for field in (h,combo,q):
        path = torch.cat((x[:,:,-1:],field),2)
        local, terms = kinematic(path)
        if arm!="vorticity_motion":
            predicted = predict(terms.roll((7,15),(2,3)) if displaced else terms,beta)
            local = unpatch(tiles(local.unsqueeze(-1)).squeeze(-1)-predicted,20)
        features.append(F.pad((local/motion[:,None,None,None]).asinh(),(2,2,2,2)))
    return torch.stack(features,1)


class TransportCorrector(nn.Module):
    def __init__(self,scale,arm,width=16):
        super().__init__()
        self.scale,self.arm = scale,arm
        self.head = DenseHead(width)
        self.alternate = nn.Conv3d(2,12,1,bias=False)
        self.transport = nn.Conv3d(3,12,1,bias=False)

    def forward(self,x,h,c,q,error,anchors=ANCHORS):
        centres = dict(zip(ANCHORS,(h,c)))
        other = dict(zip(ANCHORS,(c,h)))
        n,count = len(x),len(anchors)
        base = torch.cat([centres[a] for a in anchors])
        alternate = torch.cat([other[a] for a in anchors])
        prefix = torch.cat([x]*count)
        native = torch.cat([q]*count)
        tags = torch.cat([q.new_full((n,),ANCHORS.index(a)) for a in anchors])
        field,support,unit = design(prefix,native,base,tags,torch.cat([error]*count))
        z = cues(x,h,c,q,self.arm,self.scale)
        condition = self.transport(torch.cat([z]*count))
        extra = self.alternate(((alternate-base)/unit).asinh())
        delta,state = self.head(field+condition+extra,support,self.scale,return_state=True)
        return dict(zip(anchors,(base+delta).split(n))),{},state
