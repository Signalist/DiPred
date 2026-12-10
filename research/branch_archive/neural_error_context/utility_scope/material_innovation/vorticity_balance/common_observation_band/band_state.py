"""Local neural readout of paired, physically spaced auxiliary hindcast errors."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from band_geometry import lowpass
from local_context_operator import CUTS, SCALE, pool

ARMS = ("band_ordered", "band_mismatched", "band_motion", "full_ordered")


def gather_frames(x, i):
    return x.gather(2, i[:, None, :, None, None].expand(-1, x.shape[1], -1, *x.shape[-2:]))


@torch.no_grad()
def support_pairs(x, rate, helper, cutoff):
    """Encode four issued hindcast leads at each cut using only the given observations."""
    if x.shape[1:] != (2, 20, 32, 64) or not ((rate == 1) | (rate == 2)).all():
        raise ValueError("Support requires 20 observations on the registered .02 s or .04 s clock")
    begin = torch.arange(2, device=x.device)[None].expand(len(x), -1)
    end = begin + (3-rate[:, None])
    assert torch.equal((end-begin)*rate[:, None], torch.full_like(begin, 2))

    def compress(value):
        return pool(value if cutoff is None else lowpass(value, cutoff))/SCALE

    entries = []
    for cut in CUTS:
        past = x[:, :, :cut].contiguous()
        forecast, options = helper.forecasts(past)
        known = x[:, :, cut:cut+4]
        assert forecast.shape == known.shape
        error = compress(known-forecast)
        observed_motion = compress(known-x[:, :, cut-1:cut+3])
        point_movement = compress(forecast-past[:, :, -1:])
        point_contrast = compress(forecast-options[:, :, 0])
        prefix_movement = compress(past[:, :, -1:]-past[:, :, -5:-4]).expand_as(point_movement)
        position = ((begin+1)*rate[:, None]/2).to(x)
        age = torch.stack((position, torch.full_like(position, (20-cut)/12)), dim=1)
        age = age[..., None, None].expand(-1, -1, -1, *error.shape[-2:])
        context = torch.cat((*(gather_frames(t, begin).asinh()
                              for t in (point_movement, point_contrast, prefix_movement)), age), dim=1)
        entries.append((context, gather_frames(error,begin), gather_frames(error,end),
                        gather_frames(observed_motion,begin), gather_frames(observed_motion,end)))
    return tuple(torch.cat(values, dim=2) for values in zip(*entries))


def offset_after(x, offset):
    indexes = torch.arange(x.shape[2], device=x.device)[None] + offset[:, None]*2
    return gather_frames(x, indexes.remainder(x.shape[2]))


def match_norm(value, reference):
    measure = value.square().sum(1, keepdim=True).sqrt()
    size = reference.square().sum(1, keepdim=True).sqrt()
    return value*(size/measure.clamp_min(1e-10))


def arm_inputs(packet, arm, offset=None):
    if arm not in ARMS:
        raise ValueError(arm)
    context, before, after, motion_before, motion_after = packet
    if arm == "band_mismatched":
        after = offset_after(after, offset)
    elif arm == "band_motion":
        before, after = match_norm(motion_before, before), match_norm(motion_after, after)
    return context, before.asinh(), after.asinh()


def per_pair(inputs, projection, n):
    return projection(inputs.transpose(1, 2).flatten(0, 1)).unflatten(0, (n, -1)).transpose(1, 2)


class BandState(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Sequential(nn.Conv2d(10, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 8, 1))
        self.value = nn.Sequential(nn.Conv2d(8, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 10, 1))
        self.query = nn.Sequential(nn.Conv3d(24, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(16, 16, (3, 1, 1), dilation=(4, 1, 1), padding=(4, 0, 0)),
                                   nn.SiLU())
        self.query_key = nn.Conv3d(16, 8, 1)
        self.immediate = nn.Conv3d(16, 2, 1)
        self.decode = nn.Sequential(nn.Conv3d(26, 12, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(12, 2, 1, bias=False))
        nn.init.zeros_(self.immediate.weight)
        nn.init.zeros_(self.immediate.bias)
        nn.init.zeros_(self.decode[-1].weight)

    def forward(self, drive, local, context, before, after, erase=False):
        n = len(drive)
        local = local.unsqueeze(2).expand(-1, -1, drive.shape[2], -1, -1)
        query = self.query(torch.cat((drive, local), dim=1))[:, :, 1:]
        key = per_pair(torch.cat((context, before), dim=1), self.key, n)
        products = before*after
        turn = before[:, :1]*after[:, 1:2] - before[:, 1:2]*after[:, :1]
        response = torch.cat((before, after, after-before, products.sum(dim=1, keepdim=True), turn), dim=1)
        values = per_pair(response, self.value, n) - per_pair(torch.zeros_like(response), self.value, n)
        logits = torch.einsum("ncthw,ncshw->ntshw", self.query_key(query), key)/math.sqrt(key.shape[1])
        weights = logits.softmax(dim=2)
        state = torch.einsum("ntshw,nvshw->nvthw", weights, values)
        zero = torch.zeros_like(state)
        direct = self.immediate(query)
        dependent = self.decode(torch.cat((query, zero if erase else state), dim=1))
        dependent = dependent - self.decode(torch.cat((query, zero), dim=1))

        def to_velocity(change):
            dense = F.interpolate(change, size=(19,32,64), mode="trilinear", align_corners=True)
            return SCALE*F.pad(dense, (0,0,0,0,1,0))

        return to_velocity(direct+dependent), state, to_velocity(dependent)
