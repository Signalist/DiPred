"""Neural point corrections in a forecast-derived local temporal direction."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from audit_direction import time_derivative
from episode_model import UNIT
from intersection import field, orthogonal, patches, unit
from pair_model import PairCorrection, prepare as pair_prepare
from residual_coordinates import previous_clock

ARMS = ("phase_paired", "phase_forward", "phase_rotated", "free_paired")


@dataclass
class PhaseInputs:
    pair: object
    axes: torch.Tensor
    direction: torch.Tensor
    rotated: torch.Tensor
    norm: torch.Tensor
    features: torch.Tensor

    def __len__(self):
        return len(self.pair)


@torch.no_grad()
def prepare(item, p, past, auxiliaries):
    pair = pair_prepare(item, p, past, auxiliaries)
    data = item.base.fine.data
    one = unit(patches(data.direction).double())
    native = patches(data.native-data.centers[:, 1]).double()
    two = unit(native-(native*one).sum(-1, keepdim=True)*one)
    axes = torch.stack((one, two), dim=3)
    raw = time_derivative(p)
    tangent = orthogonal(patches(raw).double(), axes)
    magnitude = tangent.norm(dim=-1, keepdim=True)
    normal = torch.where(magnitude > 1e-8, tangent/magnitude.clamp_min(1e-8), 0)
    a, b = tangent.chunk(2, dim=-1)
    rotated = orthogonal(torch.cat((-b, a), dim=-1), axes)
    rotated = rotated-(rotated*normal).sum(-1, keepdim=True)*normal
    size = rotated.norm(dim=-1, keepdim=True)
    wrong = torch.where(size > 1e-8, rotated/size.clamp_min(1e-8), normal)
    support = field(tangent, p)
    features = (F.avg_pool3d(support, (1, 2, 2))/UNIT).asinh()
    return PhaseInputs(pair, axes, normal, wrong, magnitude, features)


class PhaseCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        core = PairCorrection()
        self.query, self.past, self.join = core.query, core.past, core.join
        self.key, self.value = core.key, core.value
        self.lookup = nn.Conv3d(24, 12, 1)
        self.decode = nn.Sequential(nn.Conv3d(36, 20, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(20, 4, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, inputs, ids, arm):
        pack = inputs.pair
        base = pack.item.base.fine
        q, s, rates, v, _ = base.reading(ids, 0, "pooled_free")
        q, s = self.query(q), self.past(s)
        s = s.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        h = self.join(torch.cat((q, previous_clock(q, rates), s), dim=1))
        p = pack.anchor[ids]
        action = (F.avg_pool3d(p-v, (1, 2, 2))/UNIT).asinh()
        h = torch.cat((h, action, inputs.features[ids]), dim=1)
        q = self.lookup(F.avg_pool3d(h, (1, 2, 2)))
        known = pack.keys[ids]
        if arm == "phase_forward":
            values = (pack.forward[ids], pack.forward_action[ids])
        else:
            values = (pack.even[ids], pack.odd[ids])
        token = (torch.cat(values, 1)/UNIT).asinh()
        weights = torch.einsum("ncthw,nckhw->ntkhw", q, self.key(known))/sqrt(q.shape[1])
        state = torch.einsum("ntkhw,nckhw->ncthw", weights.softmax(dim=2),
                             self.value(torch.cat((known, token), 1)))
        query = F.interpolate(state, size=h.shape[2:], mode="trilinear", align_corners=False)
        raw = self.decode(torch.cat((h, query), 1))
        large = UNIT*F.interpolate(raw, size=p.shape[2:], mode="trilinear", align_corners=False)
        branches = large.chunk(2, dim=1)
        first, second = (orthogonal(patches(x).double(), inputs.axes[ids]) for x in branches)
        if arm == "free_paired":
            summed = field((first+second)/sqrt(2), p)
            return p+summed, summed, torch.zeros_like(summed), state
        direction = (inputs.rotated if arm == "phase_rotated" else inputs.direction)[ids]
        strength = inputs.norm[ids]
        coefficient = (second*direction).sum(-1, keepdim=True)
        bound = strength/2
        selected = bound*(coefficient/bound.clamp_min(1e-8)).tanh()*direction
        complement = first-(first*direction).sum(-1, keepdim=True)*direction
        change, phase = field(complement+selected, p), field(selected, p)
        return p+change, change, phase, state


@torch.inference_mode()
def predict(net, inputs, arm):
    ids = torch.arange(len(inputs), device=inputs.pair.anchor.device)
    rows = [net(inputs, index, arm)[:3] for index in ids.split(8)]
    return tuple(torch.cat(p) for p in zip(*rows))
