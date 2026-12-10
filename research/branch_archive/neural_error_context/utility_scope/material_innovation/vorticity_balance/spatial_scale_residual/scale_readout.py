"""Decode an incremental velocity field in two orthogonal spatial detail bands."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from audit_scale import LEAD_BLOCKS
from episode_model import UNIT

ARMS = ('native_signed', 'motion_signed', 'mismatched_native', 'native_motion_support', 'amplitude_only')


def average(x, side):
    return F.avg_pool3d(x, (1, side, side))


def expand(x, side):
    return x.repeat_interleave(side, -2).repeat_interleave(side, -1)


def centered(x):
    return x - x.mean(dim=2, keepdim=True)


def bands(x):
    medium = expand(average(x, 2), 2)
    coarse = expand(average(x, 4), 4)
    return x-medium, medium-coarse


def rms_match(x, ref):
    axes = tuple(range(1, x.ndim))
    norm = x.square().mean(axes, keepdim=True).sqrt()
    scale = ref.square().mean(axes, keepdim=True).sqrt()
    scaled = x * (scale / norm.clamp_min(1e-9))
    torch.testing.assert_close(scaled.square().mean(axes, keepdim=True).sqrt(), scale, rtol=2e-5, atol=2e-8)
    return scaled


def band_query(x, reference):
    return torch.cat(tuple(torch.cat(tuple(rms_match(a[:, :, k], b[:, :, k])
               for k in LEAD_BLOCKS.values()), dim=2) for a, b in zip(bands(x), bands(reference))), dim=1)


@dataclass
class ReadoutInputs:
    point: torch.Tensor
    common: torch.Tensor
    drivers: dict
    correct_support: torch.Tensor
    motion_support: torch.Tensor
    amplitude: tuple

    def __len__(self):
        return len(self.point)


@torch.no_grad()
def inputs(x, p, b, rates, pair, perm=None):
    assert x.shape == p.shape == b.shape and p.shape[1:] == (2, 20, 32, 64)
    v, known = average(p, 4), average(x, 4)
    delta = (known[:, :, -1:] - known[:, :, -5:-4])/4
    native = centered(average(b, 4)-v)
    time = torch.arange(1, 21, dtype=v.dtype, device=v.device)[None, None, :, None, None]
    lead = (time/20).expand_as(v[:, :1])
    cadence = rates[:, None, None, None, None].expand_as(lead)/2
    history = (known[:, :, -1:], delta, known.diff(dim=2).square().mean(dim=2, keepdim=True).sqrt())
    common = torch.cat(tuple((a/UNIT).asinh() for a in (v, centered(v), *(h.expand_as(v) for h in history)))
                       + (lead, cadence), dim=1)
    drivers = {'native': torch.cat(bands(native), dim=1), 'motion': band_query(centered(time*delta), native)}
    if perm is not None:
        drivers['mismatch'] = band_query(native[perm], native)
    # Keys hold the observed target and the two observation clocks from the same prefix tasks.
    support = pair.keys[:, (0, 1, 6, 7)]
    motion = rms_match(pair.forward_action, pair.forward)
    true_support = torch.cat((support, (pair.forward/UNIT).asinh()), dim=1)
    motion_support = torch.cat((support, (motion/UNIT).asinh()), dim=1)
    assert torch.isfinite(common).all() and torch.isfinite(true_support).all()
    return ReadoutInputs(p, common, {key:(d/UNIT).asinh() for key,d in drivers.items()}, true_support,
                         motion_support, bands(centered(v)))


def amplitude_projection(velocity, basis, tile):
    # Fit the instantaneous coefficient over both components and one parent cell of the detail band.
    dot = average((velocity*basis).sum(1, keepdim=True), tile)
    energy = average(basis.square().sum(1, keepdim=True), tile)
    return expand(dot/energy.clamp_min(1e-12), tile)*basis


class ScaleReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Conv3d(6, 12, 3, padding=1), nn.SiLU(), nn.Conv3d(12, 8, 1))
        self.query = nn.Sequential(nn.Conv3d(16, 20, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(20, 20, 3, padding=(2, 1, 1), dilation=(2, 1, 1)), nn.SiLU())
        self.decoder = nn.Sequential(nn.Conv3d(28, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, 4, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, data, index, arm):
        key = {'motion_signed':'motion','mismatched_native':'mismatch'}.get(arm, 'native')
        history = data.motion_support if arm == 'native_motion_support' else data.correct_support
        query = self.query(torch.cat((data.common[index], data.drivers[key][index]), dim=1))
        state = self.context(history[index]).mean(dim=2, keepdim=True)
        z = self.decoder(torch.cat((query, state.expand(-1, -1, query.size(2), -1, -1)), dim=1))
        a, b = z.chunk(2, dim=1)
        fine, coarse = bands(a)[0], bands(b)[1]
        if arm == 'amplitude_only':
            fine = amplitude_projection(fine, data.amplitude[0][index], 2)
            coarse = amplitude_projection(coarse, data.amplitude[1][index], 4)
        action = expand(UNIT*centered(fine+coarse), 4)
        return data.point[index]+action, action, state


@torch.inference_mode()
def predict(model, data, arm):
    values = (model(data, ids, arm)[:2] for ids in torch.arange(len(data), device=data.point.device).split(8))
    return tuple(torch.cat(parts) for parts in zip(*values))
