"""Two causal short forecast families with matched observed supervision."""

import torch
from torch import nn

from episode_model import UNIT, coarse
from phase_response import AGES_04, cells, issue, prefixes
from support_age import physical_history, positions


class OrderedPrefix(nn.Module):
    """Five-frame temporal features with the same persistence origin."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv3d(2,16,3,padding=1),nn.SiLU())
        self.combine = nn.Sequential(nn.Conv2d(32,10,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(10,6,3,padding=1),nn.SiLU())
        self.output = nn.Conv2d(6,2,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,past,rates,leads):
        features = self.encode((past/UNIT).asinh())
        shape = self.combine(torch.cat((features[:,:,-1],features.mean(2)),dim=1))
        return past[:,:,-1]+UNIT*self.output(shape),shape


@torch.no_grad()
def observed_inputs(x,rates):
    field = coarse(physical_history(x,rates))
    indices,target = positions(x.device,AGES_04,1)
    packet = prefixes(field,indices)
    return field,packet,field[:,:,target]


def point_one(model,packet):
    # Match the batching used for the registered training draw.
    n,t,c,l,h,w = packet.shape
    x = packet.reshape(n*t,c,l,h,w)
    step = torch.ones(n*t,dtype=torch.long,device=x.device)
    forecast,_ = model(x,2*step,step)
    return forecast.reshape(n,t,2,h,w).transpose(1,2)


@torch.no_grad()
def pair_errors(models,packet,observed):
    a,b = [issue(model,packet).double() for model in models]
    truth = observed.double()
    e_a,e_b = (truth-g for g in (a,b))
    difference = .5*(b-a)
    mean = .5*(e_a+e_b)
    torch.testing.assert_close(.5*(e_a-e_b),difference,atol=5e-16,rtol=1e-11)
    m,d = (cells(item) for item in (mean,difference))
    direction = d/d.norm(dim=-1,keepdim=True).clamp_min(1e-15)
    orth = m-(m*direction).sum(dim=-1,keepdim=True)*direction
    torch.testing.assert_close((orth*direction).sum(dim=-1),torch.zeros_like(orth[...,0]),rtol=0,atol=8e-15)
    return a,b,e_a,e_b,mean,difference,orth
