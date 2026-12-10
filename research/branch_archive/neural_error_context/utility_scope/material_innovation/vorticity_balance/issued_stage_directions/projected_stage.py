"""Attach a learned signed response to the same forecast-derived directions."""
from torch import nn
import torch
from torch.nn import functional as F

from episode_model import UNIT,matched_mismatch
from stage_direction_head import DirectionHead
from stage_geometry import reconstruct

MODES=("projected_signed","projected_wrong","projected_absolute")


def projected_support(axes,error):
    n,t,h,w,_,rank=axes.shape
    a=axes.reshape(n,t,h,w,2,4,2,2,rank).unflatten(5,(2,2)).mean(dim=6)
    b=error.reshape(n,2,3,2,h,2,w,2).permute(0,4,6,1,3,5,7,2)
    result=torch.einsum("nthwclxyr,nhwclxyj->nthwrj",a,b)/16
    return result.flatten(-2).permute(0,4,1,2,3)


class ProjectedDirection(DirectionHead):
    def __init__(self):
        super().__init__()
        self.response=nn.Sequential(nn.Conv3d(29,16,1),nn.SiLU(),nn.Conv3d(16,3,1))
        nn.init.zeros_(self.response[-1].weight)
        nn.init.zeros_(self.response[-1].bias)

    def forward(self,q,common,support,error,axes,arm):
        d,a,free,w=super().forward(q,common,support,error,axes,"stage_updates")
        extra=error
        if arm=="projected_wrong":
            extra=matched_mismatch(extra)
        elif arm=="projected_absolute":
            extra=extra.abs()
        match=projected_support(axes,extra)
        local=F.avg_pool3d(torch.cat((q,common),dim=1),(4,2,2))
        value=self.response(torch.cat((local,match.asinh()),dim=1)).tanh()
        signal=reconstruct(axes,value.permute(0,2,3,4,1)*UNIT)
        return d+signal,a+signal,free,w+value
