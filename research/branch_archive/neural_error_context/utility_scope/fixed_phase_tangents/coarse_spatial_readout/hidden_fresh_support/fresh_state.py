"""Spatial residual state and matching query-condition construction."""

import torch
from torch import nn

from clock_support import common_history
from generator_corrector import _unit, _vectors
from local_corrector import assemble, expand, pool


ARMS={
    "parallel_raw":("raw",False),
    "parallel_motion":("motion",False),
    "parallel_stale":("stale",False),
    "parallel_fresh":("fresh",False),
    "parallel_shifted":("shift",False),
    "recurrent_fresh":("fresh",True),
    "recurrent_motion":("motion",True),
}
CUTS=(8,12,16)


@torch.no_grad()
def lawful_features(fields, forecasts):
    x,b,h,a=(fields[k].cuda() for k in ("x","b","h","hidden"))
    rate=torch.as_tensor([q["rate"] for q in fields["rows"]],device=x.device)
    s0=x.new_zeros((len(x),8,1,32,64))
    data=assemble(x,b,h,a,rate,(common_history(x,rate),s0))
    s=data["scale"]
    observed=torch.stack([x[:,:,k:k+4] for k in CUTS],1)
    old=torch.stack([x[:,:,k-1:k] for k in CUTS],1)
    signed=observed-forecasts["short"].cuda()
    past,same=_vectors(signed[:,:2]),_vectors(signed[:,1:])
    motion=_vectors((observed-old)[:,1:])
    amplitudes=torch.cat([v.square().sum(2).sqrt() for v in (past,same)],1).div(s).log1p()
    auxiliary=pool((forecasts["whole"].cuda()-a)/s).asinh()
    query=torch.cat((data["query"],auxiliary,amplitudes.expand(-1,-1,20,-1,-1)),1)
    sign=_unit(same)
    shifted=sign.roll((1,4),dims=(-2,-1))
    torch.testing.assert_close(sign.square().sum((2,4,5)),shifted.square().sum((2,4,5)),rtol=2e-6,atol=3e-6)
    directions={"raw":torch.zeros_like(same),"motion":_unit(motion),"stale":_unit(past),
                "fresh":sign,"shift":shifted}
    q={k:torch.cat((query,v.flatten(1,2).expand(-1,-1,20,-1,-1)),1) for k,v in directions.items()}
    return q,a,s


class FreshResidual(nn.Module):
    def __init__(self,width=14):
        super().__init__()
        self.encode=nn.Sequential(nn.Conv3d(34,width,3,padding=1),nn.SiLU())
        self.initial=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.SiLU())
        self.update=nn.Sequential(nn.Conv2d(2*width,width,3,padding=1),nn.SiLU())
        self.decode=nn.Conv3d(2*width,2,1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self,query,anchor,scale,carry):
        current=self.encode(query)
        state=self.initial(current.mean(2))
        if carry:
            trail=[]
            for frame in current.unbind(2):
                state=self.update(torch.cat((frame,state),1))
                trail.append(state)
            state_series=torch.stack(trail,2)
        else:
            initial=state[:,:,None].expand_as(current)
            prepared=torch.cat((current,initial),1).transpose(1,2).flatten(0,1)
            state_series=self.update(prepared).unflatten(0,(len(query),20)).transpose(1,2)
        delta=expand(self.decode(torch.cat((current,state_series),1)))*scale
        return anchor+delta,state_series
