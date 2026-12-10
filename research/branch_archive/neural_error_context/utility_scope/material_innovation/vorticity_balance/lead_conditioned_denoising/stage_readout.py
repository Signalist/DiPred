"""Query same-trajectory stage changes separately at each issued physical lead."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT
from residual_coordinates import previous_clock

ARMS = ("aligned_stage", "mispaired_stage", "physical_stage", "energy_stage")


@dataclass
class Stages:
    issued: object
    delta_clean: torch.Tensor
    delta_hidden: torch.Tensor
    donors: torch.Tensor

    def __len__(self):
        return len(self.issued)


def measured_energy(x):
    return x.square().mean(1, keepdim=True).sqrt()


def align_energy(x, strength):
    norm = measured_energy(x)
    return torch.where(norm > 1e-10, x/norm.clamp_min(1e-10), torch.ones_like(x))*strength


def physical_query(clean):
    leads = torch.arange(clean.shape[3], device=clean.device)
    lagged = (leads[:, None]+torch.arange(-7, 9, device=clean.device)).clamp(0, len(leads)-1)
    return clean[:, :, :, lagged].permute(0, 1, 4, 2, 3, 5, 6).flatten(1, 2)


class StageReadout(nn.Module):
    def __init__(self):
        super().__init__()
        core = ActualPredictorReadout()
        self.query, self.past, self.join = core.query, core.past, core.join
        self.clock_query = nn.Conv3d(22, 12, 1)
        self.stage = nn.Conv3d(36, 24, 1)
        self.decode = nn.Sequential(nn.Conv3d(34, 20, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(20, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, stage, ids, arm):
        inputs = stage.issued
        item = inputs.diagonal.original.base.fine
        q, s, rates, anchor, _ = item.reading(ids, 0, "pooled_free")
        q, s = self.query(q), self.past(s)
        s = s.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        features = self.join(torch.cat((q, previous_clock(q, rates), s), dim=1))
        p = inputs.base[ids]
        displacement = F.avg_pool3d(p-anchor, (1, 2, 2))
        high = torch.cat((features, (displacement/UNIT).asinh()), dim=1)
        coarse = self.clock_query(F.avg_pool3d(high, (1, 2, 2)))
        clean = stage.delta_clean[ids]
        hidden = stage.delta_hidden[ids].unsqueeze(3)
        rms = measured_energy(hidden).expand(-1, -1, -1, clean.shape[3], -1, -1)
        if arm == "physical_stage":
            field = align_energy(physical_query(clean), rms)
        elif arm == "mispaired_stage":
            field = align_energy(stage.delta_hidden[stage.donors[ids]].unsqueeze(3), rms)
        elif arm == "energy_stage":
            field = rms.expand(-1, hidden.shape[1], -1, -1, -1, -1)
        else:
            field = hidden.expand(-1, -1, -1, clean.shape[3], -1, -1)
        # The metadata channels are identical in all four arms.
        n, _, stages, t, h, w = field.shape
        clock = clean.new_tensor((-1., 0., 1.)).view(1, 1, stages, 1, 1, 1).expand(n, 1, stages, t, h, w)
        packet = torch.cat((field.asinh(), (clean/UNIT).asinh(), rms.asinh(), clock), dim=1)
        packet = packet.transpose(1, 2).reshape(n*stages, 36, t, h, w)
        key, value = self.stage(packet).reshape(n, stages, 24, t, h, w).chunk(2, dim=2)
        affinity = (key*coarse[:, None]).sum(2)/sqrt(key.shape[2])
        state = (affinity.softmax(dim=1).unsqueeze(2)*value).sum(1)
        state_high = F.interpolate(state, size=high.shape[2:], mode="trilinear", align_corners=False)
        raw = UNIT*F.interpolate(self.decode(torch.cat((high, state_high), 1)), size=p.shape[2:],
                                 mode="trilinear", align_corners=False)
        delta = inputs.projector.project(raw, ids, mean_free=False)
        return p+delta, delta, state
