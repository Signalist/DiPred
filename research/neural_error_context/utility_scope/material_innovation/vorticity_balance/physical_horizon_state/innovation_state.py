"""Read signed changes in lawful observed prediction error and transport their effect."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from horizon_state import features as horizon_features
from local_context_operator import SCALE, pool


MODES = ("integrate_signed", "parallel_signed", "integrate_misaligned", "integrate_motion")


def mismatch_indices(n, seed):
    generator = torch.Generator().manual_seed(seed)
    jumps = torch.randint(1, 3, (n, 3, 1), generator=generator)
    locations = torch.arange(3)[None, None]
    groups = torch.arange(3)[None, :, None]
    return ((locations + jumps) % 3 + 3 * groups).reshape(n, 9)


def features(part, observed, first, point, rate, seed):
    axes, q, _, initial, _, _, dt = horizon_features(part, observed, first, point, rate)
    a, e, _, _ = part["features"]
    ds = a.reshape(len(a), a.shape[1], 3, 4, *a.shape[-2:])
    dy = e.reshape(len(e), e.shape[1], 3, 4, *e.shape[-2:])
    move = part["motion"].reshape_as(dy)
    keys = torch.cat((ds[:, :, :, 1:], ds.diff(dim=3)), dim=1).flatten(2, 3)
    values = dy.diff(dim=3).flatten(2, 3)
    mv = move.diff(dim=3).flatten(2, 3)
    wanted = values.square().sum(dim=1, keepdim=True).sqrt()
    magnitude = mv.square().sum(dim=1, keepdim=True).sqrt()
    mv = mv * wanted / magnitude.clamp_min(1e-8)
    index = mismatch_indices(len(e), seed).to(values.device)[:, None, :, None, None].expand_as(values)
    swap = torch.gather(values, 2, index)
    return axes, q, initial, keys, values, swap, mv, dt


class InnovationState(nn.Module):
    def __init__(self):
        super().__init__()
        self.lead_weights = nn.Parameter(torch.zeros(2, 20, 5))
        self.key = nn.Sequential(nn.Conv3d(16, 12, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                 nn.Conv3d(12, 8, 1))
        self.value = nn.Sequential(nn.Conv3d(2, 8, (1, 3, 3), padding=(0, 1, 1), bias=False), nn.Tanh())
        self.query = nn.Sequential(nn.Conv3d(16, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(16, 16, (3, 1, 1), padding=(3, 0, 0), dilation=(3, 1, 1)), nn.SiLU())
        self.lookup = nn.Conv3d(16, 8, 1)
        self.direct = nn.Conv3d(16, 2, 1)
        self.mix = nn.Sequential(nn.Conv3d(24, 12, 1), nn.SiLU(), nn.Conv3d(12, 2, 1, bias=False))
        self.clock_gate = nn.Conv3d(16, 1, 1)
        for layer in (self.direct, self.mix[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, axes, q, initial, support, delta, swap, mv, rate, mode, *, erase=False):
        if mode == "integrate_misaligned":
            delta = swap
        elif mode == "integrate_motion":
            delta = mv
        elif mode not in MODES:
            raise ValueError(mode)
        if erase:
            delta = torch.zeros_like(delta)
        lead = torch.arange(1, 21, device=q.device, dtype=q.dtype)[None].expand(len(q), -1)
        time = (lead * rate[:, None] / 20)[:, None, :, None, None].expand_as(q[:, :1])
        visible = (pool(initial.unsqueeze(2)) / SCALE).asinh().expand(-1, -1, 20, -1, -1)
        hidden = self.query(torch.cat((q, visible, time), dim=1))
        query, key = self.lookup(hidden), self.key(support)
        attention = torch.einsum("bcthw,bckhw->btkhw", query, key) / math.sqrt(key.shape[1])
        state = torch.einsum("btkhw,bckhw->bcthw", attention.softmax(dim=2), self.value(delta))
        novel = self.mix(torch.cat((hidden, state), dim=1))
        # Center the branch on an empty error state. Its output vanishes in the state-erasure intervention.
        neutral = self.mix(torch.cat((hidden, torch.zeros_like(state)), dim=1))
        tendency = (novel - neutral) * self.clock_gate(hidden).sigmoid()
        if mode == "parallel_signed":
            propagated = tendency
        else:
            duration = rate[:, None, None, None, None] / 5
            propagated = F.pad(tendency[:, :, 1:].cumsum(dim=2) * duration, (0, 0, 0, 0, 1, 0))
        free = self.direct(hidden) + propagated
        free = F.interpolate(free, size=(20, *initial.shape[-2:]), mode="trilinear", align_corners=True)
        basis = torch.cat((axes, initial[:, None, :, None].expand(-1, -1, -1, 20, -1, -1)), dim=1)
        weights = self.lead_weights[rate.long() - 1].transpose(1, 2)
        fitted = (basis * weights[:, :, None, :, None, None]).sum(dim=1)
        change = fitted + SCALE * free
        return F.pad(change[:, :, 1:], (0, 0, 0, 0, 1, 0)), state, propagated
