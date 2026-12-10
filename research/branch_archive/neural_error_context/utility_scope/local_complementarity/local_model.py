"""A causal local state with a paired gate and a free signed velocity correction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from direction_data import tiles
from kinematics_data import physical


def orthogonal(field, direction):
    free, relative = tiles(field), tiles(direction)
    norm = relative.square().mean(-1, keepdim=True)
    product = (free * relative).mean(-1, keepdim=True)
    return physical(free - relative * (product / norm.clamp_min(1e-18)))


class LocalResidual(nn.Module):
    def __init__(self, mode, start, velocity_scale, width=20):
        super().__init__()
        self.mode = mode
        self.velocity_scale = velocity_scale
        self.history = nn.Conv2d(16, width, 5, padding=2, stride=2)
        self.current = nn.Conv3d(19, width, (1, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2))
        self.state = nn.Conv3d(width, width * 2, (1, 3, 3), padding=(0, 1, 1))
        self.pair = nn.Sequential(nn.Conv3d(width * 2, width, 1), nn.SiLU(), nn.Conv3d(width, 1, 1))
        self.free = nn.Sequential(nn.Conv3d(width * 2, width, (1, 3, 3), padding=(0, 1, 1)),
                                  nn.SiLU(), nn.Conv3d(width, 8, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.constant_(self.pair[-1].bias, math.log(start / (1 - start)))
        nn.init.zeros_(self.free[-1].weight)
        nn.init.zeros_(self.free[-1].bias)
        if mode == "pair_only":
            self.free.requires_grad_(False)

    def latent(self, field, context):
        instant = F.silu(self.current(field))
        initial = F.silu(self.history(context))
        proposal, retention = self.state(instant + initial[:, :, None]).chunk(2, dim=1)
        memory = initial
        states = []
        for step, keep in zip(proposal.unbind(2), retention.unbind(2)):
            memory = torch.lerp(step.tanh(), memory, keep.sigmoid())
            states.append(memory)
        dynamic = torch.stack(states, dim=2)
        return torch.cat((instant, dynamic), 1), dynamic

    def gates(self, hidden):
        local = F.avg_pool3d(hidden, (1, 4, 4))
        if self.mode == "global_lead":
            local = local.mean((-2, -1), keepdim=True)
        elif self.mode == "local_static":
            local = local.mean(2, keepdim=True)
        elif self.mode == "displaced":
            local = local.roll((1, 2), dims=(-2, -1))
        patches = self.pair(local).float().sigmoid().expand(-1, -1, 20, 4, 8)
        return patches.repeat_interleave(8, -2).repeat_interleave(8, -1)

    def forward(self, field, context, h, combo):
        joined, hidden = self.latent(field, context)
        alpha = self.gates(joined)
        delta = combo - h
        pair = alpha * delta
        if self.mode == "pair_only":
            extra = torch.zeros_like(delta)
        else:
            code = self.free(joined).transpose(1, 2)
            dense = F.pixel_shuffle(code, 2).transpose(1, 2).float() * self.velocity_scale
            extra = orthogonal(dense, delta)
        return h + pair + extra, alpha, pair, extra, hidden
