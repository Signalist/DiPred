"""Transport recurrent vector states by an observed optical displacement."""

import torch
from torch import nn
from torch.nn import functional as F

from episode_model import UNIT, coarse
from residual_coordinates import perpendicular, to_world

ARMS = ("forward_state", "reverse_state", "fixed_state", "forward_proposal")


def optical_displacement(field):
    """Fit u(t)-u(t-1) = -grad(u) dot displacement on a short observed sequence."""
    a = field[:, :, -7:-1] / UNIT
    b = field[:, :, -6:] / UNIT
    west = F.pad(a[..., 1:], (0, 1, 0, 0, 0, 0), mode="replicate")
    east = F.pad(a[..., :-1], (1, 0, 0, 0, 0, 0), mode="replicate")
    north = F.pad(a[..., 1:, :], (0, 0, 0, 1, 0, 0), mode="replicate")
    south = F.pad(a[..., :-1, :], (0, 0, 1, 0, 0, 0), mode="replicate")
    dx, dy, z = (west-east)*.5, (north-south)*.5, a-b
    terms = torch.stack(((dx*dx).mean((1, 2)), (dx*dy).mean((1, 2)), (dy*dy).mean((1, 2)),
                         (dx*z).mean((1, 2)), (dy*z).mean((1, 2))), dim=1)
    xx, xy, yy, a, b = F.avg_pool2d(terms, 3, stride=1, padding=1, count_include_pad=False).unbind(1)
    damping = .02 * (xx + yy) + .0002
    xx, yy = xx + damping, yy + damping
    det = (xx * yy - xy.square()).clamp_min(1e-10)
    drift = torch.stack((yy*a - xy*b, xx*b - xy*a), dim=1) / det[:, None]
    return drift * (1.25 / drift.norm(dim=1, keepdim=True).clamp_min(1.25))


def sampling_grid(displacement):
    n, _, h, w = displacement.shape
    space = [torch.linspace(-1, 1, x, device=displacement.device, dtype=displacement.dtype) for x in (h, w)]
    v, u = torch.meshgrid(*space, indexing="ij")
    points = torch.stack((u, v), dim=-1)
    step = displacement.new_tensor((2/(w-1), 2/(h-1)))
    return points[None].expand(n, -1, -1, -1) - displacement.movedim(1, -1) * step


def warp(x, grid):
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def transport(v, axis, grid):
    n, c, h, w = v.shape
    pairs = v.reshape(n, c//2, 2, h, w)
    direction, normal = axis.unsqueeze(1), perpendicular(axis).unsqueeze(1)
    world = direction * pairs[:, :, :1] + normal * pairs[:, :, 1:]
    displaced = warp(world.flatten(1, 2), grid).reshape(n, c//2, 2, h, w)
    u = (displaced * direction).sum(2)
    v = (displaced * normal).sum(2)
    return torch.stack((u, v), dim=2).flatten(1, 2)


@torch.no_grad()
def support_transport(common):
    history = coarse(common)
    d = optical_displacement(history[:, :, :-2])
    grids = [sampling_grid(k*d) for k in (1, -1, 0)]
    prev, target = history[:, :, -3:-1], history[:, :, -2:]
    output = torch.stack([torch.stack([
        (warp(x, grid) - y).square().mean((1, 2, 3)) for x, y in zip(prev.unbind(2), target.unbind(2))
    ], dim=1) for grid in grids], dim=1)
    return d, output


class StateTransport(nn.Module):
    def __init__(self):
        super().__init__()
        self.current = nn.Sequential(nn.Conv3d(23, 20, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU())
        self.support = nn.Sequential(nn.Conv3d(18, 12, 1), nn.SiLU())
        self.proposal = nn.Conv3d(32, 16, 1)
        self.gate = nn.Conv3d(32, 8, 1)
        self.decode = nn.Sequential(nn.Conv3d(48, 20, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU(),
                                    nn.Conv3d(20, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, x, s, axis, rate, grid, arm):
        features = torch.cat((self.current(x), self.support(s)), dim=1)
        proposal = self.proposal(features).tanh()
        keep = self.gate(features).sigmoid().repeat_interleave(2, dim=1)
        immediate = ((1-keep) * proposal).unbind(2)
        longer = rate.eq(1)[:, None, None, None]
        buffer = [torch.zeros_like(immediate[0])] * 2
        states = []
        for step, (now, gate) in enumerate(zip(immediate, keep.unbind(2))):
            previous = torch.where(longer, buffer[-2], buffer[-1])
            if step:
                previous = transport(previous, axis[:, :, 0], grid)
            field = now + gate * previous
            states.append(field)
            buffer.append(now if arm == "forward_proposal" else field)
        state = torch.stack(states, dim=2)
        decoded = to_world(self.decode(torch.cat((features, state), dim=1)), axis)
        update = UNIT * F.interpolate(decoded, size=(20, 32, 64), mode="trilinear", align_corners=False)
        return update, state, keep
