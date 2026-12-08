"""Same-physical-clock observed backtests with matched location-wise direction controls."""

from dataclasses import dataclass

import torch

from edge_state import align_norm
from episode_model import UNIT, coarse

HORIZONS = (1, 2)
AGES = {1: {"earlier": (4, 3), "recent": (1, 0)},
        2: {"earlier": (3, 2), "recent": (1, 0)}}
MODES = ("signed", "motion", "swapped")


@dataclass
class Support:
    keys: torch.Tensor
    signed: torch.Tensor
    motion: torch.Tensor
    swapped: torch.Tensor
    auxiliary_mse: torch.Tensor
    persistence_mse: torch.Tensor

    def field(self, kind):
        return getattr(self, kind)


def physical_history(x, rate):
    if x.ndim != 5 or x.shape[1:] != (2,20,32,64) or len(x) != len(rate):
        raise ValueError("Expected 20 physical velocity frames for each registered rate.")
    if not bool((rate.eq(1)|rate.eq(2)).all()):
        raise ValueError("Expected a 0.02 s or 0.04 s sampling code.")
    return torch.where(rate.eq(1)[:,None,None,None,None],x[:,:,1::2],x[:,:,-10:])


def positions(device, age, gap):
    target = 9-torch.as_tensor(age,device=device,dtype=torch.long)
    history = target[:,None]-gap-torch.arange(4,-1,-1,device=device)
    assert (history<target[:,None]).all() and int(history.min())>=0 and int(target.max())<=9
    return history,target


@torch.no_grad()
def estimate(model, x, age, gap):
    history,target = positions(x.device,age,gap)
    n,c,_,h,w = x.shape
    inputs = x[:,:,history].permute(0,2,1,3,4,5).reshape(n*len(age),c,5,h,w)
    leads = torch.full((len(inputs),),gap,device=x.device,dtype=torch.long)
    rates = torch.full_like(leads,2)
    g,_ = model(inputs,rates,leads)
    result = g.reshape(n,len(age),2,h,w).transpose(1,2)
    return result,x[:,:,target],x[:,:,history[:,-1]],x[:,:,target-1]


@torch.no_grad()
def compute(model, x, rate, verify=False):
    slow = coarse(physical_history(x,rate))
    evidence = {}
    for gap in HORIZONS:
        for label,age in AGES[gap].items():
            point,actual,last,previous = estimate(model,slow,age,gap)
            error = actual-point
            magnitude = error.norm(dim=1,keepdim=True)
            motion = align_norm(point-last,magnitude)
            wrong = align_norm(error.flip(2),magnitude)
            for v in (motion,wrong):
                torch.testing.assert_close(v.norm(dim=1,keepdim=True),magnitude,rtol=3e-6,atol=2e-8)
            age_channel = -x.new_tensor(age)[None,None,:,None,None].expand_as(magnitude)/10
            keys = torch.cat(((torch.cat((actual,actual-previous,magnitude),dim=1)/UNIT).asinh(),age_channel),dim=1)
            values = tuple((field/UNIT).asinh() for field in (error,motion,wrong))
            scores = (error.square().mean((1,3,4)),(actual-last).square().mean((1,3,4)))
            evidence[(gap,label)] = Support(keys,*values,*scores)
            if verify:
                v = slow[:2].clone()
                same_batch = estimate(model,v,age,gap)[0]
                idx,_ = positions(v.device,age,gap)
                for j, slots in enumerate(idx):
                    affected = torch.ones(10,dtype=torch.bool,device=v.device)
                    affected[slots] = False
                    test = v.clone()
                    test[:,:,affected] += .375
                    torch.testing.assert_close(estimate(model,test,age,gap)[0][:,:,j],same_batch[:,:,j],
                                               atol=0,rtol=0)
    return evidence
