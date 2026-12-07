"""A physically shared residual state alongside the ordinary Native readout."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import Response, UNIT, coarse, matched_mismatch, stack
from prepare_prefix_direction import common_observed

ARMS = ("canonical_signed", "canonical_mismatch", "flexible_signed", "canonical_without_explicit_native")


@dataclass
class StateInput:
    forecast: object
    history: torch.Tensor
    ticks: torch.Tensor
    anchor_low: torch.Tensor

    @property
    def anchor(self):
        return self.forecast.anchor

    def __len__(self):
        return len(self.forecast)

    def view(self, ix, arm):
        inp = self.forecast.view(ix, "ridge_without_explicit_native" if arm==ARMS[-1] else "direct_moment")
        return inp[:4], self.history[ix], self.ticks[ix], self.anchor_low[ix], arm


def state_input(x, rate, forecast):
    takes = torch.arange(1,21,device=x.device)*rate.long()[:,None]
    common = coarse(common_observed(x,rate))
    return StateInput(forecast, common, takes, coarse(forecast.anchor))


def combine(a,b):
    return StateInput(stack(a.forecast,b.forecast), torch.cat((a.history,b.history)), torch.cat((a.ticks,b.ticks)),
                      torch.cat((a.anchor_low,b.anchor_low)))


class SharedState(nn.Module):
    def __init__(self):
        super().__init__()
        self.direct = Response()
        self.local = nn.Sequential(nn.Conv2d(32,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,16,3,padding=1),nn.SiLU())
        self.evaluate_time = nn.Conv3d(8,16,1)
        self.speed = nn.Conv3d(2,16,1,bias=False)
        self.shared = nn.Sequential(nn.Conv3d(16,12,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(12,2,1))
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.shared[-1].bias)

    def forward(self, base, observations, ticks, anchor, arm):
        _, _, _, error = base
        signal = matched_mismatch(error) if arm == "canonical_mismatch" else error
        history = (observations/UNIT).asinh()
        local = self.local(torch.cat((history.flatten(1,2),signal.asinh().flatten(1,2)),dim=1)).unsqueeze(2)
        t = ticks.to(local.dtype)*.02
        basis = [(t/f).sin() for f in (.06,.14,.29)] + [(t/f).cos() for f in (.06,.14,.29)] + [t,t.square()]
        timing = self.evaluate_time(torch.stack(basis,dim=1).unsqueeze(-1).unsqueeze(-1))
        displacement = ((anchor-observations[:,:,-1:])/UNIT).asinh()
        conditional = displacement if arm=="flexible_signed" else torch.zeros_like(displacement)
        feature = F.silu(local+timing+self.speed(conditional+(history[:,:,-1:]-history[:,:,-2:-1])))
        low = self.shared(feature)
        common = UNIT*F.interpolate(low,size=(20,32,64),mode="trilinear",align_corners=False)
        current, _, _ = self.direct(*base,"direct_moment")
        return current+common, common, current, feature
