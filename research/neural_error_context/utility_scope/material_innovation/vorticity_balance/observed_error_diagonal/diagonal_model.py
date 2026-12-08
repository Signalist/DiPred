"""Learn a free velocity residual from forecast disagreements and observed common errors."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT, coarse
from fit_observed_diagonal import TARGETS, diagonal, forecast, truth
from residual_coordinates import previous_clock
from state_model import issued

ARMS = ("diagonal_signed", "diagonal_unsigned", "diagonal_mispaired", "diagonal_disagreement")


@dataclass
class DiagonalFeatures:
    original: object
    keys: torch.Tensor
    common: torch.Tensor
    wrong: torch.Tensor

    def __len__(self):
        return len(self.original)


@torch.no_grad()
def prepare(item, prefix):
    past = coarse(item.base.fine.data.past)
    points = torch.cat([forecast(prefix, x)[0] for x in past.split(32)])
    residual, spread = diagonal(points, truth(past))
    observation = past[:, :, TARGETS]
    change = observation-past[:, :, [t-1 for t in TARGETS]]
    shared = torch.cat((observation, change, spread[:, :, :, 0], spread[:, :, :, 1]), dim=1)
    opposite = residual.roll((1, 4), dims=(2, 4))
    want = residual.norm(dim=1, keepdim=True)
    have = opposite.norm(dim=1, keepdim=True)
    independent = torch.stack((-residual[:, 1], residual[:, 0]), dim=1)
    wrong = torch.where(have > 1e-10, opposite*want/have.clamp_min(1e-10), independent)
    torch.testing.assert_close(wrong.norm(dim=1, keepdim=True), want, rtol=2e-5, atol=2e-8)
    assert shared.shape[1:] == (8, 3, 8, 16)
    return DiagonalFeatures(item, (shared/UNIT).asinh(), residual, wrong)


def common_view(inputs, i, arm):
    value = inputs.common[i]
    if arm == "diagonal_unsigned":
        return value.abs()
    if arm == "diagonal_mispaired":
        return inputs.wrong[i]
    if arm == "diagonal_disagreement":
        return torch.zeros_like(value)
    return value


class DiagonalCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        shared = ActualPredictorReadout()
        self.query, self.past, self.join = shared.query, shared.past, shared.join
        self.key = nn.Conv3d(9, 12, (1, 3, 3), padding=(0, 1, 1))
        self.value = nn.Sequential(nn.Conv3d(11, 12, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.lookup = nn.Conv3d(22, 12, 1)
        self.decode = nn.Sequential(nn.Conv3d(34, 20, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(20, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, pack, i, arm):
        base = pack.original.base.fine
        q, s, rate, _, _ = base.reading(i, 0, "pooled_free")
        q = self.query(q)
        past = self.past(s).unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        hidden = self.join(torch.cat((q, previous_clock(q, rate), past), dim=1))
        old = pack.original.action[i]
        action = F.avg_pool3d(old, (1, 2, 2))
        fine = torch.cat((hidden, (action/UNIT).asinh()), dim=1)
        look = self.lookup(F.avg_pool3d(fine, (1, 2, 2)))
        keys = pack.keys[i]
        age = keys.new_tensor((-.08, -.04, 0.)).view(1, 1, 3, 1, 1)
        keys = torch.cat((keys, age.expand(len(i), 1, 3, 8, 16)/.04), 1)
        match = torch.einsum("ncthw,ncshw->ntshw", look, self.key(keys))/sqrt(12)
        signal = (common_view(pack, i, arm)/UNIT).asinh()
        state = torch.einsum("ntshw,ncshw->ncthw", match.softmax(dim=2),
                             self.value(torch.cat((keys, signal), 1)))
        context = F.interpolate(state, size=fine.shape[2:], mode="trilinear", align_corners=False)
        update = self.decode(torch.cat((fine, context), 1))
        delta = UNIT*F.interpolate(update, size=old.shape[2:], mode="trilinear", align_corners=False)
        return issued(pack.original, i)+delta, delta, state


@torch.inference_mode()
def predict(net, pack, arm):
    batches = [net(pack, i, arm)[:2] for i in torch.arange(len(pack), device=pack.keys.device).split(8)]
    return tuple(torch.cat(values) for values in zip(*batches))
