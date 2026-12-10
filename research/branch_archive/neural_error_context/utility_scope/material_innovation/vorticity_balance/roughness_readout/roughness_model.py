"""A free pressure-free velocity readout conditioned on observed high-band curvature."""
import torch
from torch import nn
from torch.nn import functional as F

from audit_deformation import derivative
from ridge_data import SCALE

ARMS = ("aligned", "shifted", "global", "history_query", "strict_history")


def pool(x):
    return F.avg_pool3d(x, (1, 4, 4))


def roughness(x, rate):
    visible = torch.where(rate[:, None, None, None, None] == 1, x[:, :, 1::2], x[:, :, -10:])
    middle = visible[:, :, 1:-1]
    neighbors = (visible[:, :, :-2] + visible[:, :, 2:]) * .5
    bend = middle - neighbors
    coarse = pool(bend).repeat_interleave(4, dim=3).repeat_interleave(4, dim=4)
    local_rms = (pool((bend - coarse).square()).mean(2) + 1e-10).sqrt()
    motion = pool((visible[:, :, 2:] - visible[:, :, :-2]) * .5)
    slow_rms = (motion.square().mean(2) + 1e-10).sqrt()
    return local_rms, slow_rms


@torch.no_grad()
def features(x, base, history, native, rate):
    last = x[:, :, -1:]
    hx = (pool(x - last).flatten(1, 2) / SCALE).asinh()
    high, low = roughness(x, rate)
    global_level = (high.square().mean((-2, -1), keepdim=True) + 1e-10).sqrt()
    local = (high / SCALE).asinh()
    global_level = (global_level / SCALE).asinh().expand_as(local)
    low = (low / SCALE).asinh()
    gap = native - base
    base_delta = torch.diff(base, dim=2, prepend=last)
    fields = torch.cat((base - last, history - last, gap, derivative(gap, 2), base_delta,
                        derivative(base, 3), derivative(base, 4)), dim=1)
    query = (pool(fields) / SCALE).asinh()
    t = (torch.arange(1, 21, device=x.device, dtype=x.dtype) / 20)[None, None, :, None, None]
    t = t.expand_as(query[:, :1])
    rate_map = rate.to(x)[:, None, None, None, None].expand_as(t)
    return hx, torch.cat((query, t, rate_map), dim=1), low, local, global_level


def mapped(values, arm):
    hx, query, low, local, global_level = values
    if arm == "shifted":
        location = local.roll((4, 8), dims=(-2, -1))
    elif arm == "global":
        location = global_level
    else:
        location = local
    return hx, query, torch.cat((low, location, global_level), dim=1)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.observe = nn.Conv2d(40, 12, 3, padding=1)
        self.embed = nn.Conv3d(16, 16, 3, padding=1)
        self.condition = nn.Conv2d(6, 24, 3, padding=1)
        self.merge = nn.Conv3d(28, 16, 3, padding=1)
        self.decode = nn.Conv3d(16, 16, (1, 3, 3), padding=(0, 1, 1))
        self.issue = nn.Conv3d(16, 2, 1)
        nn.init.zeros_(self.issue.weight)
        nn.init.zeros_(self.issue.bias)

    def forward(self, observations, query, rough):
        history = F.silu(self.observe(observations))
        gain, bias = self.condition(rough).chunk(2, dim=1)
        local = history * (1 + gain.tanh()) + bias
        local = local.unsqueeze(2).expand(-1, -1, query.size(2), -1, -1)
        condition = F.silu(self.embed(query))
        hidden = self.merge(torch.cat((condition, local), dim=1))
        increment = self.issue(F.silu(self.decode(F.silu(hidden))))
        return F.interpolate(increment, size=(20, 32, 64), mode="trilinear", align_corners=True) * SCALE, hidden
