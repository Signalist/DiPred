"""Learn a bounded gain for a frozen vector correction with observed-only features."""

from dataclasses import dataclass

import torch
from torch import nn

from clock_model import observed_time
from conditioned_model import signed_support
from episode_model import UNIT, coarse

ARMS = ("aligned_gain","motion_gain","clock_gain")
BASE_FEATURES = 5
FEATURES = BASE_FEATURES+6


def correlate(signal, support):
    a = signal/UNIT
    b = support
    numerator = torch.einsum("ncthw,nckhw->ntk",a,b)
    left = a.square().sum((1,3,4)).sqrt()
    right = b.square().sum((1,3,4)).sqrt()
    return numerator/(left[:,:,None]*right[:,None,:]).clamp_min(1e-10)


@torch.no_grad()
def features(data, action, interval=None):
    n,_,t,_,_ = action.shape
    dt = .02*data.rates if interval is None else torch.full_like(data.rates,interval)
    lead = torch.arange(1,t+1,device=dt.device,dtype=dt.dtype)
    seconds = dt[:,None]*lead[None]
    reference = observed_time(data.past,data.rates,dt)
    energy = (action.square().mean((1,3,4))/UNIT**2).clamp_min(1e-10).log()
    choice = data.native-data.centers[:,0]
    authority = (choice.square().mean((1,3,4))/UNIT**2).clamp_min(1e-10).log()
    base = torch.stack(((seconds/.04).log1p(),(seconds/reference[:,None]).log1p(),
                        (dt/.04).log()[:,None].expand(n,t),energy,authority),dim=2)
    a = signed_support(data.sound)
    b = signed_support(data.movement)
    power_a = a.square().mean((1,3,4),keepdim=True)
    power_b = b.square().mean((1,3,4),keepdim=True).clamp_min(1e-10)
    sample = coarse(action)
    error = correlate(sample,a)
    motion = correlate(sample,b*(power_a/power_b).sqrt())
    assert base.shape == (n,t,BASE_FEATURES) and error.shape == motion.shape == (n,t,6)
    assert torch.isfinite(base).all() and torch.isfinite(error).all() and torch.isfinite(motion).all()
    return base,error,motion


@dataclass
class GainInput:
    anchor: torch.Tensor
    action: torch.Tensor
    base: torch.Tensor
    error: torch.Tensor
    motion: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    def fields(self, i, arm):
        if arm=="aligned_gain":
            z = self.error[i]
        elif arm=="motion_gain":
            z = self.motion[i]
        else:
            z = torch.zeros_like(self.error[i])
        return torch.cat((self.base[i],z),dim=2)


def normalized(anchor,action,variables,center,scale):
    base,error,motion = variables
    x = ((base-center[:BASE_FEATURES])/scale[:BASE_FEATURES]).clamp(-6,6)
    y,z = [((value-center[BASE_FEATURES:])/scale[BASE_FEATURES:]).clamp(-6,6) for value in (error,motion)]
    return GainInput(anchor,action,x,y,z)


class GainHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(FEATURES,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.feature[-1].weight)
        nn.init.zeros_(self.feature[-1].bias)

    def forward(self, packet, ids, arm):
        amount = 2*self.feature(packet.fields(ids,arm)).sigmoid().squeeze(-1)
        action = amount[:,None,:,None,None]*packet.action[ids]
        return packet.anchor[ids]+action,action,amount
