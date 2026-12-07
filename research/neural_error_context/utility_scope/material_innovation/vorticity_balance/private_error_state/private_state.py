"""Train a private spatial error state without changing the first physical prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from horizon_state import features as horizon_features
from local_context_operator import SCALE, pool

MODES = ("recurrent_seed", "parallel_seed", "recurrent_motion", "parallel_motion")


def features(part, observed, first, point, rate):
    axes, drive, local, seed, _, direction, dt = horizon_features(part, observed, first, point, rate)
    seed_pool = (pool(seed.unsqueeze(2)) / SCALE).asinh()
    conflict = (pool(direction.unsqueeze(2)) / SCALE).asinh()
    # Full seed and point prediction are also available to the shared immediate readout.
    time = torch.arange(1, 21, dtype=dt.dtype, device=dt.device)[None] * dt[:, None] / 20
    encoded_time = time[:, None, :, None, None].expand_as(drive[:, :1])
    drive = torch.cat((drive, seed_pool.expand(-1, -1, 20, -1, -1), encoded_time), dim=1)
    basis = torch.cat((axes, seed[:, None, :, None].expand(-1, -1, -1, 20, -1, -1)), dim=1)
    return basis, drive, local, seed_pool.squeeze(2), conflict.squeeze(2), dt.long()


class PrivateState(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(2, 20, 5))
        self.initialize = nn.Sequential(nn.Conv2d(10, 12, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(12, 12, 3, padding=1), nn.Tanh())
        self.query = nn.Sequential(nn.Conv3d(16, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(16, 16, (3, 1, 1), dilation=(4, 1, 1), padding=(4, 0, 0)),
                                   nn.SiLU())
        self.update = nn.Conv2d(28, 24, 3, padding=1)
        self.immediate = nn.Conv3d(16, 2, 1)
        self.read = nn.Sequential(nn.Conv3d(28, 12, 1), nn.SiLU(), nn.Conv3d(12, 2, 1, bias=False))
        for layer in (self.immediate, self.read[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def cell(self, context, previous, origin):
        update, gate = self.update(torch.cat((context, previous), dim=1)).chunk(2, dim=1)
        return origin + update.tanh() * gate.sigmoid()

    def forward(self, basis, drive, local, seed, movement, rate, mode, *, reset=False, stop=False):
        if mode not in MODES:
            raise ValueError(mode)
        initial = movement if mode.endswith("motion") else seed
        origin = self.initialize(torch.cat((local, initial), dim=1))
        context = self.query(drive)
        live = context[:, :, 1:]
        if mode.startswith("parallel") or reset:
            frames = live.shape[2]
            flat = live.transpose(1, 2).reshape(-1, live.shape[1], *live.shape[-2:])
            memory = origin.repeat_interleave(frames, dim=0)
            state = self.cell(flat, memory, memory).reshape(
                len(context), frames, origin.shape[1], *origin.shape[-2:],
            ).transpose(1, 2)
        else:
            state_seq = []
            previous = origin
            for current in live.unbind(dim=2):
                previous = self.cell(current, previous, origin)
                state_seq.append(previous)
                if stop:
                    previous = previous.detach()
            state = torch.stack(state_seq, dim=2)
        readout = self.read(torch.cat((live, state), dim=1))
        neutral = self.read(torch.cat((live, torch.zeros_like(state)), dim=1))
        dependent = F.interpolate(readout - neutral, size=(19, *basis.shape[-2:]), mode="trilinear",
                                   align_corners=True) * SCALE
        direct = F.interpolate(self.immediate(live), size=(19, *basis.shape[-2:]), mode="trilinear",
                                align_corners=True) * SCALE
        weights = self.coefficients[rate - 1, 1:].transpose(1, 2)
        fitted = (basis[:, :, :, 1:] * weights[:, :, None, :, None, None]).sum(dim=1)
        change = F.pad(direct + dependent + fitted, (0, 0, 0, 0, 1, 0))
        return change, state, dependent
