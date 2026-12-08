"""Condition a bounded mixture of forecast-specific transport actions."""

import torch
from torch import nn

from ladder import direction, energy_match, pairs_terms
from phase_basis import rms
from phase_state import support_response

ARMS = {
    "signed_span": "signed_state",
    "shifted_span": "shifted_state",
    "unsigned_span": "unsigned_state",
}
STEPS = (60, 180, 360)
PRODUCERS = ("native", "history", "calibrated")
LINEAR = "signed_linear_span"


def make_actions(x,obs,center,native,history,blend,cap,helper,beta):
    if obs is None:
        obs = support_response(x,helper)
    x0,x1 = blend-native,center-blend
    stages = (native,history,center)
    signed = 4*obs["signed_state"][:, :, :8].mean(1)
    cap = torch.minimum(cap, rms(direction(center,signed))*beta)
    # Degenerate directions get zero energy only when all arms share that restriction.
    raw={}
    for arm,k in ARMS.items():
        shift = 4*obs[k][:, :, :8].mean(1)
        raw[arm]=[pairs_terms(direction(f,shift),x0,x1) for f in stages]
    ok = torch.stack([rms(z) for u in raw.values() for z in u]).min(0).values > 1e-12
    cap = torch.where(ok,cap,0)
    actions={k:torch.stack([energy_match(z,cap).transpose(1,2).flatten(2) for z in v],dim=-1) for k,v in raw.items()}
    for d in actions.values():
        check=(d.square().mean(2)).sqrt()
        torch.testing.assert_close(check,cap.unsqueeze(-1).expand_as(check),rtol=8e-6,atol=3e-9)
    return actions,cap


def field(x,z,base):
    return (x@z.unsqueeze(-1)).squeeze(-1).reshape(
        base.shape[0],base.shape[2],base.shape[1],*base.shape[3:]).transpose(1,2)


def bounded(coef,G,cap):
    n2 = (coef*((G@coef.unsqueeze(-1)).squeeze(-1))).sum(-1)
    fraction = torch.where(n2>cap.square(),cap/(n2.clamp_min(1e-24).sqrt()),1.)
    return coef*fraction.unsqueeze(-1)


class TransportHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(width,20),nn.SiLU(),nn.Linear(20,3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,features,G,cap):
        return bounded(self.layers(features),G,cap)
