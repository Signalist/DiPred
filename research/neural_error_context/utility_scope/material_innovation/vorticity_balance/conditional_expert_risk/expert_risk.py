"""Local conditional moments of two legal neural forecasts."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT
from response_reliability import evidence

BLOCK = 4
AUX = .02
ARMS = ("joint_signed", "joint_motion", "joint_empty", "point", "expert_loss")


def cells(field):
    return F.avg_pool3d(field.mean(dim=1, keepdim=True), (1, BLOCK, BLOCK))


def field_map(values):
    return values.repeat_interleave(BLOCK, dim=-2).repeat_interleave(BLOCK, dim=-1)


def support_map(profile):
    signed = profile.error.movedim(-1, 2).flatten(1, 3).asinh()
    grades = evidence(profile.error, profile.predicted, profile.base, "response_signed")
    return torch.cat((signed, grades[:, [0, 1, 2, 5, 6]].mean(2)), dim=1)


@dataclass
class Context:
    features: torch.Tensor
    signed: torch.Tensor
    motion: torch.Tensor
    anchor: torch.Tensor
    direction: torch.Tensor
    weight: torch.Tensor
    energy: torch.Tensor
    prior: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    def view(self, ids, arm):
        support = self.motion[ids] if arm == "joint_motion" else self.signed[ids]
        if arm == "joint_empty":
            support = torch.zeros_like(support)
        return (self.features[ids], support, self.weight[ids], self.energy[ids], self.prior[ids])


def context(profile, motion, direction, weight, prior):
    energy = cells(direction.square()) / UNIT ** 2
    shape = energy.shape
    w = weight.expand(shape)
    x = torch.cat((profile.current, profile.explicit, energy.sqrt().asinh(), w), dim=1)
    anchor = profile.anchor + (weight - .5) * direction
    return Context(x, support_map(profile), support_map(motion), anchor, direction, w, energy, prior.expand(shape))


class RiskOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(18, 20, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU())
        self.support = nn.Sequential(nn.Conv2d(17, 8, 1), nn.SiLU())
        self.hidden = nn.Sequential(nn.Conv3d(28, 12, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.head = nn.Conv3d(12, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, observed, weight, energy, prior):
        s = self.support(observed).unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)
        state = self.hidden(torch.cat((self.query(x), s), dim=1))
        adjust, log_scale = self.head(state).chunk(2, dim=1)
        gain = .65 * adjust.tanh() * log_scale.sigmoid()
        actual = (weight + gain).clamp(0, 1)
        delta = actual - weight
        excess = prior * (2 * log_scale.tanh()).exp()
        moment = excess + energy * delta.square()
        return actual, delta, moment, state


def observation_terms(y, data):
    r = y - data.anchor
    ss = cells(r.square()) / UNIT ** 2
    cross = cells(r * data.direction) / UNIT ** 2
    return ss, cross


def risks(moment, product, energy, weight):
    a = moment + 2 * weight * product + weight.square() * energy
    h = moment - 2 * (1 - weight) * product + (1 - weight).square() * energy
    joint = moment + (2 * weight - 1) * product - weight * (1 - weight) * energy
    return a, h, joint


def objectives(actual, delta, moment, proper, cross, energy, weight, arm):
    mse = proper - 2 * delta * cross + delta.square() * energy
    ratio = proper / moment
    # This positive-mean score is defined without a probability law for individual cells.
    aux = ratio + moment.log()
    a, h, _ = risks(proper, cross, energy, weight)
    separate = a + actual * (h - a)
    if arm == "expert_loss":
        loss = separate.mean()
    elif arm == "point":
        loss = mse.mean()
    else:
        loss = mse.mean() + AUX * aux.mean()
    return loss, mse, aux, separate


@torch.inference_mode()
def predict(net, data, arm):
    points, scales, scalars = [], [], []
    for ix in torch.arange(len(data)).split(8):
        weights, delta, moment, _ = net(*data.view(ix, arm))
        points.append(data.anchor[ix] + field_map(delta) * data.direction[ix])
        scales.append(moment)
        scalars.append(weights)
    return tuple(torch.cat(p) for p in (points, scalars, scales))


def issue_from_weights(data, weight):
    return data.anchor + field_map(weight - data.weight) * data.direction
