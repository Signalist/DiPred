"""Learn a local signed response to longer, strictly observed hindcasts."""
import torch
from torch import nn

from horizon_data import KEYS

ARMS = ("long_aligned","long_misplaced","long_short","long_activity")


def weighted_response(weights,lead,values):
    center=(weights*lead).sum(-1,keepdim=True)
    offset=lead-center
    intercept=(weights[...,None]*values).sum(-2)
    centered=(weights*offset)[...,None]
    slope=(centered*values).sum(-2)/((weights*offset.square()).sum(-1,keepdim=True)+.03)
    projected=intercept+(.525-center)*slope
    return torch.cat((intercept.asinh(),projected.asinh()),-1)


class HorizonResponse(nn.Module):
    def __init__(self,width,hidden=24):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(width,hidden,1),nn.SiLU(),
                nn.Conv2d(hidden,hidden,3,padding=1),nn.SiLU())
        self.keys=nn.Sequential(nn.Linear(KEYS+2,hidden),nn.Tanh(),nn.Linear(hidden,hidden))
        self.decoder=nn.Sequential(nn.Linear(hidden+4,hidden),nn.SiLU(),nn.Linear(hidden,2))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,x,scale,keys,paired,misplaced,arm):
        q=self.encoder(x.movedim(-1,1).contiguous()).movedim(1,-1)
        v=paired if arm!="long_misplaced" else misplaced
        if arm=="long_activity":
            v=torch.zeros_like(v)
        k=self.keys(torch.cat((keys,v.asinh()),-1))
        attention=torch.einsum("bxyh,bxyth->bxyt",q,k)*q.shape[-1]**-.5
        if arm=="long_short":
            attention=attention.masked_fill(~keys[...,-2].bool(),float("-inf"))
        w=attention.softmax(-1)
        m=weighted_response(w,keys[...,-1],v)
        a=scale[...,None]*torch.tanh(self.decoder(torch.cat((q,m),-1)))
        return a,w,m
