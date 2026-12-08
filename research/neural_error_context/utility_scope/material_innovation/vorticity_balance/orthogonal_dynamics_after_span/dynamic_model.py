"""Predict spatial innovations from legal observed errors and the current issued trajectory."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from diagonal_model import ARMS, DiagonalCorrection, common_view
from episode_model import UNIT
from intersection import Geometry, geometry
from recurrent_rotation import causal_summary
from residual_coordinates import previous_clock

MODES = ("exact_recurrent", "exact_parallel", "exact_mispaired", "exact_disagreement", "orthogonal_recurrent")


@dataclass
class DynamicInputs:
    diagonal: object
    base: torch.Tensor
    projector: Geometry

    def __len__(self):
        return len(self.diagonal)


def packet(diagonal, base):
    d = diagonal.original.base.fine.data
    return DynamicInputs(diagonal, base, geometry(d.direction, d.native-d.centers[:, 1]))


class DynamicCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        raw = DiagonalCorrection()
        self.query, self.past, self.join = raw.query, raw.past, raw.join
        self.key, self.value, self.lookup = raw.key, raw.value, raw.lookup
        self.generate = nn.Conv3d(34, 24, 1)
        self.initialize = nn.Conv2d(12, 12, 1)
        self.decode = nn.Sequential(nn.Conv3d(46, 20, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(20, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, item, i, mode):
        pack = item.diagonal
        fine = pack.original.base.fine
        q, s, rate, v, _ = fine.reading(i, 0, "pooled_free")
        q, s = self.query(q), self.past(s)
        past = s.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        h = self.join(torch.cat((q, previous_clock(q, rate), past), dim=1))
        p = item.base[i]
        action = F.avg_pool3d(p-v, (1, 2, 2))
        fine = torch.cat((h, (action/UNIT).asinh()), dim=1)
        coarse = F.avg_pool3d(fine, (1, 2, 2))
        keys = pack.keys[i]
        age = keys.new_tensor((-2., -1., 0.)).view(1, 1, 3, 1, 1).expand(len(i), 1, 3, 8, 16)
        keys = torch.cat((keys, age), dim=1)
        match = torch.einsum("ncthw,ncshw->ntshw", self.lookup(coarse), self.key(keys))/sqrt(12)
        arm = {"exact_mispaired": ARMS[2], "exact_disagreement": ARMS[3]}.get(mode, ARMS[0])
        common = (common_view(pack, i, arm)/UNIT).asinh()
        values = self.value(torch.cat((keys, common), dim=1))
        observed = torch.einsum("ntshw,ncshw->ncthw", match.softmax(dim=2), values)
        local, gate = self.generate(torch.cat((coarse, observed), dim=1)).chunk(2, dim=1)
        initial = self.initialize(F.avg_pool2d(s, 2)).tanh()
        signal = local.tanh()
        previous = torch.cat((initial.unsqueeze(2), signal[:, :, :-1]), dim=2)
        innovation = signal-previous
        mode_ = "parallel_state" if mode == "exact_parallel" else "recurrent_one"
        z = causal_summary(innovation, .05+.9*gate.sigmoid(), initial, mode_)
        added = F.interpolate(torch.cat((observed, z), dim=1), size=fine.shape[2:], mode="trilinear",
                              align_corners=False)
        u = UNIT*F.interpolate(self.decode(torch.cat((fine, added), dim=1)), size=p.shape[2:],
                              mode="trilinear", align_corners=False)
        delta = item.projector.project(u, i, mean_free=mode != "orthogonal_recurrent")
        return p+delta, delta, z


@torch.inference_mode()
def predict(net, item, mode):
    ids = torch.arange(len(item), device=item.base.device)
    pairs = [net(item, i, mode)[:2] for i in ids.split(8)]
    return tuple(torch.cat(fields) for fields in zip(*pairs))
