"""Decode a lawful first-frame residual on a physical or index lead coordinate."""

import torch
from torch import nn
from torch.nn import functional as F

import frame_reference
from estimate_seed_persistence import motion
from local_context_operator import SCALE, pool

MODES = ("physical_seed", "index_seed", "physical_motion", "physical_local_norm")


def features(part, observed, first, point, rate):
    _, errors, _, leader = part["features"]
    raw_axes = frame_reference.fields(part, observed, point)
    obs_move = observed[:, :, -1] - observed[:, :, -2]
    seed_size = first.square().sum(dim=1, keepdim=True).sqrt()
    move_size = obs_move.square().sum(dim=1, keepdim=True).sqrt()
    local_norm = obs_move * (seed_size / move_size.clamp_min(1e-8))
    fields = ((pool(observed[:, :, -1:]) / SCALE).asinh().squeeze(2),
              (pool(observed[:, :, -1:] - observed[:, :, -5:-4]) / SCALE).asinh().squeeze(2),
              errors.mean(dim=2).asinh(),
              errors.square().mean(dim=2).sqrt().asinh())
    local = torch.cat(fields, dim=1)
    drive = torch.cat((leader[:, :11], (pool(point - part["c"]) / SCALE).asinh()), dim=1)
    dt = rate.to(point)
    return raw_axes, drive, local, first, motion(observed, first), local_norm, dt


class HorizonState(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(10, 12, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(12, 12, 3, padding=1), nn.SiLU())
        self.query = nn.Sequential(nn.Conv3d(13, 12, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(12, 12, (3, 1, 1), dilation=(3, 1, 1), padding=(3, 0, 0)), nn.SiLU())
        self.clock = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU())
        self.global_axes = nn.Linear(24, 5)
        self.local_head = nn.Sequential(nn.Conv3d(36, 12, 1), nn.SiLU(), nn.Conv3d(12, 7, 1))
        for last in (self.local_head[-1], self.global_axes):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, axes, drive, local, seed, movement, direction, rate, mode, *, erase=False):
        if mode == "physical_motion":
            seed = movement
        elif mode == "physical_local_norm":
            seed = direction
        elif mode not in MODES:
            raise ValueError(mode)
        if erase:
            seed = torch.zeros_like(seed)

        state = self.encoder(torch.cat((local, (pool(seed.unsqueeze(2)).squeeze(2) / SCALE).asinh()), dim=1))
        lead = torch.arange(1, 21, device=rate.device, dtype=rate.dtype)[None].expand(len(rate), -1) / 20
        coordinate = lead if mode == "index_seed" else lead * rate[:, None]
        time = self.clock(torch.stack((coordinate, torch.log1p(5 * coordinate), rate[:, None].expand_as(lead)), dim=-1))
        scale, shift = time.transpose(1, 2)[..., None, None].chunk(2, dim=1)
        q = self.query(drive)
        local_state = state.unsqueeze(2).expand_as(q)
        dynamic = torch.cat((q, local_state, q * scale.tanh() + shift), dim=1)
        read = self.local_head(dynamic)
        read = F.interpolate(read, size=(20, *seed.shape[-2:]), mode="trilinear", align_corners=True)
        weights = self.global_axes(time).transpose(1, 2)[..., None, None] + read[:, :5]
        basis = torch.cat((axes, seed[:, None, :, None].expand(-1, -1, -1, 20, -1, -1)), dim=1)
        change = (basis * weights.unsqueeze(2)).sum(dim=1) + SCALE * read[:, 5:]
        return F.pad(change[:, :, 1:], (0, 0, 0, 0, 1, 0)), state
