"""Use two issued neural predictions with a separately identifiable local mixing path."""

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT, coarse
from forecast_stress import with_fields
from response_reliability import ResponseReliability


def profile_for_two(profile, x, rate, issued, history, native):
    mid = .5 * (issued + history)
    result = with_fields(profile, x, rate, mid, native, history)
    result.explicit = (coarse(torch.cat((issued - history, native - issued), dim=1)) / UNIT).asinh()
    return result


def orthogonal(delta, direction):
    block = (1, 4, 4)
    inner = F.avg_pool3d((delta * direction).sum(1, keepdim=True), block)
    energy = F.avg_pool3d(direction.square().sum(1, keepdim=True), block)
    coefficient = torch.where(energy > 1e-12, inner / energy.clamp_min(1e-12), 0)
    return delta - direction * coefficient.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)


class TwoForecasts(ResponseReliability):
    def __init__(self):
        super().__init__()
        self.decode[-1] = nn.Conv3d(18, 3, 1)
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def fields(self, profile, direction, ids, arm):
        out, state, _, _ = self(*profile.view(ids, "response_signed"), "response_parallel")
        vector = out[:, :2]
        gain = (out[:, 2:] / UNIT).tanh()
        if arm == "free_vector":
            mixing = torch.zeros_like(vector)
            remaining = vector * (1 + gain)
        else:
            mixing = gain * direction[ids]
            remaining = orthogonal(vector, direction[ids])
        return profile.anchor[ids] + mixing + remaining, state, gain, mixing, remaining


@torch.inference_mode()
def predict_two(model, profile, direction, arm):
    return tuple(torch.cat(parts) for parts in zip(*[
        model.fields(profile, direction, ix, arm)
        for ix in torch.arange(len(profile)).split(8)
    ]))
