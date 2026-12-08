"""Learn residual vectors conditioned on genuine issued predictors."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT, basis_context, coarse
from prepare_prefix_direction import common_observed
from residual_coordinates import previous_clock
from two_forecast_operator import orthogonal

STEPS = (240, 480, 960)
ARMS = ("inverse_only", "native_expert_only", "pooled_free", "endpoints_free", "pooled_motion",
        "inverse_orth", "pooled_orth", "endpoints_orth", "history_only")
ALTERNATIVES = ("source_inverse", "native_expert", "history_expert", "native_backbone", "source_lead_blend")


@dataclass
class Issuance:
    centers: torch.Tensor
    past: torch.Tensor
    native: torch.Tensor
    history: torch.Tensor
    direction: torch.Tensor
    sound: torch.Tensor
    movement: torch.Tensor
    rates: torch.Tensor
    elapsed: torch.Tensor

    def __len__(self):
        return len(self.centers)

    def reading(self, index, candidate, arm):
        v = self.centers[index, candidate]
        h = self.history[index]
        obs = self.past[index]
        rate = self.rates[index]
        d = self.direction[index]
        b = self.native[index]
        if arm == "history_only":
            assert torch.as_tensor(candidate).eq(2).all()
            b, d = h, h - obs[:, :, -1:]
        vectors = coarse(torch.cat((b-v, h-v, d), dim=1))
        anchor_low = coarse(v)
        drift = anchor_low - previous_clock(anchor_low, rate)
        q = torch.cat((basis_context(coarse(obs), anchor_low, self.elapsed[index]),
                       (vectors / UNIT).asinh(), (drift / UNIT).asinh()), dim=1)
        s = self.movement[index] if arm == "pooled_motion" else self.sound[index]
        return q, s, rate, v, d


def support_view(profile):
    s = profile.error.movedim(-1, 2).flatten(2, 3)
    return torch.cat((s.flatten(1, 2).asinh(), s.norm(dim=1).asinh()), dim=1)


@torch.no_grad()
def bundle(x, rate, native, a, h, profile, motion, direction, w_inv, w_lead):
    base = profile.anchor + (w_inv-.5)*direction
    lead = a + w_lead*direction
    times = .02 * rate[:, None] * torch.arange(1,21,device=x.device,dtype=x.dtype)[None]
    actual = torch.stack((base,a,h,native,lead), dim=1)
    return Issuance(actual, common_observed(x, rate), native, h, direction, support_view(profile),
                    support_view(motion), rate, times)


class ActualPredictorReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(20,24,(3,1,1),padding=(1,0,0)), nn.SiLU())
        self.past = nn.Sequential(nn.Conv2d(18,12,1), nn.SiLU())
        self.join = nn.Sequential(nn.Conv3d(60,20,(1,3,3),padding=(0,1,1)), nn.SiLU())
        self.readout = nn.Conv3d(20,2,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, q, s, rates, anchor, direction, arm):
        x = self.query(q)
        y = self.past(s).unsqueeze(2).expand(-1,-1,x.shape[2],-1,-1)
        state = self.join(torch.cat((x,previous_clock(x,rates),y),dim=1))
        lifted = F.interpolate(self.readout(state), size=(20,32,64), mode="trilinear",align_corners=False)
        delta = UNIT * lifted
        if arm.endswith("_orth"):
            delta = orthogonal(delta,direction)
        return anchor + delta, delta, state


def index_tensor(index, device):
    return torch.as_tensor(index,device=device,dtype=torch.int64)


@torch.inference_mode()
def predict(net, data, center, arm):
    pieces = [net(*data.reading(index.to(data.native.device),center,arm),arm)[:2]
              for index in torch.arange(len(data)).split(8)]
    return tuple(torch.cat([a[i] for a in pieces]) for i in range(2))
