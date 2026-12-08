"""Retrieve legal short-error examples for each lead and predict a new velocity residual."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from audit_directions import support
from audit_remaining_directions import basis_for, remove
from band_geometry import coefficients, dct_matrix
from episode_model import UNIT
from observed_pairs import TARGETS
from physical_fields import BANDS, masks

ARMS = ("signed_state", "matched_motion")


@dataclass
class StateInputs:
    anchor: torch.Tensor
    query: torch.Tensor
    keys: torch.Tensor
    signed: torch.Tensor
    motion: torch.Tensor
    mask: torch.Tensor
    directions: tuple

    def __len__(self):
        return len(self.anchor)


def join(items):
    def gather(name):
        return torch.cat([getattr(item, name) for item in items])

    names = ("anchor", "query", "keys", "signed", "motion", "mask")
    return StateInputs(*(gather(name) for name in names),
                       tuple(torch.cat(fields) for fields in zip(*(item.directions for item in items))))


@torch.no_grad()
def make_state(x, native, history, item, expert, span, orthogonal, short, rows, measured):
    anchor = expert if measured else orthogonal
    rate = x.new_tensor(rows.rate.to_numpy())
    signed, motion = support(x, rate, short)
    magnitude = signed.norm(dim=1, keepdim=True)
    power = motion.norm(dim=1, keepdim=True)
    fallback = torch.cat((torch.ones_like(power), torch.zeros_like(power)), dim=1)
    motion = magnitude * torch.where(power > 1e-9, motion / power.clamp_min(1e-9), fallback)
    torch.testing.assert_close(motion.norm(dim=1, keepdim=True), magnitude, rtol=2e-6, atol=2e-8)

    def pool(v):
        return F.avg_pool3d(v, (1, 4, 4))

    past, issued = pool(x), pool(anchor)
    known = past[:, :, list(TARGETS)]
    change = known - past[:, :, [t - 1 for t in TARGETS]]
    ago = (x.new_tensor(TARGETS) - 19)[None, None, :, None, None] * rate[:, None, None, None, None] / 20
    keys = torch.cat(((torch.cat((known, change, magnitude), dim=1) / UNIT).asinh(),
                      ago.expand_as(known[:, :1])), dim=1)
    step = torch.cat((issued[:, :, :1] - past[:, :, -1:], issued.diff(dim=2)), dim=2)
    recent = (past[:, :, -1:] - past[:, :, -5:-4]) / 4
    history_info = (past[:, :, -1:].expand_as(issued), recent.expand_as(issued))
    raw = torch.cat((issued, step, pool(native - anchor), *history_info), dim=1)
    clock = torch.arange(1, 21, dtype=x.dtype, device=x.device)[None, None, :, None, None]
    time = clock * rate[:, None, None, None, None] / 40
    query = torch.cat(((raw / UNIT).asinh(), time.expand_as(issued[:, :1]),
                       (rate[:, None, None, None, None] / 2).expand_as(issued[:, :1])), dim=1)

    data = item.base.fine.data
    legal = (data.centers[:, 0] - expert, history - expert, data.direction,
             native - data.centers[:, 1], span - expert, orthogonal - span)
    grid = masks(rows, x.double())
    mask = torch.stack([grid[name][:, :8, :16] for name in BANDS[:3]]).any(dim=0)
    band = mask[:, None, None]
    directions = basis_for(tuple((coefficients(value.double())[:, :, :, :8, :16] * band).flatten(1)
                                 for value in legal))
    return StateInputs(anchor, query, keys, (signed / UNIT).asinh(), (motion / UNIT).asinh(),
                       band, tuple(v.to(x) for v in directions))


class SupportState(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(12, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(16, 16, 3, padding=(2, 1, 1), dilation=(2, 1, 1)), nn.SiLU())
        self.key = nn.Conv3d(6, 8, (1, 3, 3), padding=(0, 1, 1))
        self.lookup = nn.Conv3d(16, 8, 1)
        self.value = nn.Sequential(nn.Conv3d(8, 12, (1, 3, 3), padding=(0, 1, 1)),
                                   nn.SiLU(), nn.Conv3d(12, 8, 1))
        self.readout = nn.Sequential(nn.Conv3d(24, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, 2, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, item, ids, arm):
        query = self.query(item.query[ids])
        keys = item.keys[ids]
        signal = item.signed if arm == "signed_state" else item.motion
        value = self.value(torch.cat((keys, signal[ids]), dim=1))
        weight = torch.einsum("ncthw,ncshw->ntshw", self.lookup(query), self.key(keys)) / sqrt(8)
        state = torch.einsum("ntshw,ncshw->ncthw", weight.softmax(dim=2), value)
        raw = self.readout(torch.cat((query, state), dim=1))
        small = coefficients(raw) * item.mask[ids]
        allowed = remove(small.flatten(1), tuple(value[ids] for value in item.directions)).reshape_as(small)
        h, w = (dct_matrix(n, raw.device, raw.dtype) for n in (32, 64))
        correction = (4 * UNIT) * (h[:8].T @ allowed @ w[:16])
        return item.anchor[ids] + correction, correction, state


@torch.inference_mode()
def predict(model, item, arm):
    combined = [model(item, ids, arm)[:2] for ids in torch.arange(len(item), device=item.anchor.device).split(8)]
    return tuple(torch.cat(fields) for fields in zip(*combined))
