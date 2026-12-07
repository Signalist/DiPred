"""Represent a free velocity correction in a coordinate built from one observed window."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT, coarse
from prepare_prefix_direction import common_observed

STEPS = (240, 480, 960)
ARMS = ("observed_coords", "world_coords", "shifted_coords", "issued_coords",
        "observed_motion", "observed_empty", "observed_history_query")


def unit_vector(x):
    size = x.norm(dim=1, keepdim=True)
    fallback = torch.zeros_like(x)
    fallback[:, 0] = 1
    return torch.where(size > 1e-6, x / size.clamp_min(1e-6), fallback)


def laboratory(axis):
    yes = torch.zeros_like(axis)
    yes[:, 0] = 1
    return yes


def perpendicular(axis):
    return torch.stack((-axis[:, 1], axis[:, 0]), dim=1)


def in_frame(vectors, axis):
    """N x V x 2 x T x H x W to N x (2V) x T x H x W."""
    a = torch.einsum("nvcthw,ncthw->nvthw", vectors, axis)
    b = torch.einsum("nvcthw,ncthw->nvthw", vectors, perpendicular(axis))
    return torch.stack((a, b), dim=2).flatten(1, 2)


def to_world(q, axis):
    return q[:, :1] * axis + q[:, 1:] * perpendicular(axis)


def previous_clock(y, rate):
    """Retrieve 0.04 s earlier issued features, holding the available edge."""
    lead = torch.arange(y.shape[2], device=y.device).view(1, 1, -1, 1, 1)
    index = (lead - (3 - rate.long())[:, None, None, None, None]).clamp_min(0).long()
    return y.gather(2, index.expand_as(y))


@dataclass
class Bundle:
    anchor: torch.Tensor
    directions: torch.Tensor
    obs_axis: torch.Tensor
    vectors: torch.Tensor
    scalar: torch.Tensor
    support: torch.Tensor
    motion: torch.Tensor
    rates: torch.Tensor
    common: torch.Tensor
    history: torch.Tensor
    native_expert: torch.Tensor

    def __len__(self):
        return len(self.anchor)

    def select(self, ix, arm):
        directions = self.directions[ix]
        axis = self.obs_axis[ix]
        axis = axis.expand(-1, -1, directions.shape[2], -1, -1)
        if arm == "world_coords":
            axis = laboratory(axis)
        elif arm == "shifted_coords":
            axis = axis.roll(4, dims=-1)
        elif arm == "issued_coords":
            axis = unit_vector(coarse(directions))
        view = self.vectors[ix]
        scalar = self.scalar[ix]
        if arm == "observed_history_query":
            view = torch.cat((view[:, :5], view[:, 7:8].expand(-1, 2, -1, -1, -1, -1), view[:, 7:]), dim=1)
            scalar = torch.cat((scalar[:, :4], view[:, 7].square().mean(1, keepdim=True).sqrt().asinh()), dim=1)
        z = in_frame(view, axis).asinh()
        s = self.motion[ix] if arm == "observed_motion" else self.support[ix]
        if arm == "observed_empty":
            s = torch.zeros_like(s)
        vectors = s.unsqueeze(3).expand(-1, -1, -1, directions.shape[2], -1, -1)
        residual = torch.cat((in_frame(vectors, axis).asinh(),
                              vectors.square().sum(2).sqrt().asinh()), dim=1)
        return torch.cat((z, scalar), dim=1), residual, axis, self.rates[ix]


@torch.no_grad()
def make_bundle(x, rates, raw_native, profile, motion, difference, ratio):
    physical = common_observed(x, rates)
    observed = coarse(physical)
    end = observed[:, :, -1:]
    short = end - observed[:, :, -2:-1]
    medium = end - observed[:, :, -4:-3]
    tendency = (observed[:, :, -5:] * x.new_tensor((-2., -1., 0., 1., 2.)).view(1, 1, 5, 1, 1)).sum(2) / 10
    # Smoothing the velocity slope before normalization preserves a reproducible local axis.
    axis = unit_vector(F.avg_pool2d(tendency, 3, stride=1, padding=1, count_include_pad=False)).unsqueeze(2)
    anchor = profile.anchor + (ratio - .5) * difference
    historical = profile.anchor + .5 * difference
    full = coarse(anchor)
    half = coarse(difference)
    vel = torch.stack((
        end.expand_as(full), short.expand_as(full), medium.expand_as(full),
        tendency.unsqueeze(2).expand_as(full), full - end, half, coarse(raw_native - anchor),
        coarse(historical - anchor), full - previous_clock(full, rates)
    ), dim=1) / UNIT
    times = x.new_tensor(.02) * torch.arange(1, 21, device=x.device, dtype=x.dtype)[None] * rates[:, None]
    time = times[:, None, :, None, None].expand_as(full[:, :1])
    recent = observed.diff(dim=2).square().mean((1, 2), keepdim=True).sqrt().expand_as(time)
    scalar = torch.cat((time / .4, time.new_ones(time.shape) * rates[:, None, None, None, None] / 2,
                        (recent / UNIT).asinh(), ratio.expand_as(time), (half.norm(dim=1, keepdim=True)/UNIT).asinh()),
                       dim=1)
    grids = [e.error.movedim(-1, 2).flatten(2, 3).transpose(1, 2) for e in (profile, motion)]
    return Bundle(anchor, difference, axis, vel, scalar, *grids, rates, physical, historical,
                  profile.anchor - .5 * difference)


class CoordinateCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.visible = nn.Sequential(nn.Conv3d(23, 20, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU())
        self.support = nn.Sequential(nn.Conv3d(18, 12, 1), nn.SiLU())
        self.mix = nn.Sequential(nn.Conv3d(52, 20, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.readout = nn.Conv3d(20, 2, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, features, outcomes, axis, rate):
        q = self.visible(features)
        s = self.support(outcomes)
        state = self.mix(torch.cat((q, previous_clock(q, rate), s), dim=1))
        coords = self.readout(state)
        physical = to_world(coords, axis)
        result = UNIT * F.interpolate(physical, size=(20, 32, 64), mode="trilinear", align_corners=False)
        return result, state


@torch.inference_mode()
def issue(net, data, arm):
    return torch.cat([net(*data.select(ids, arm))[0] for ids in torch.arange(len(data)).split(8)])
