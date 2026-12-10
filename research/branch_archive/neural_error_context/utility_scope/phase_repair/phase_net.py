"""Finite spatial deformation of a frozen neural forecast plus its matched additive control."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('warp', 'direct', 'history')


def scale_fields(x):
    mean = x.mean(2, keepdim=True)
    variance = (x - mean).square().mean(2)
    scale = (F.avg_pool2d(variance, 7, 1, 3, count_include_pad=False)
             + 0.02 * variance.mean((-2, -1), keepdim=True) + 1e-12).sqrt()
    return mean, scale.unsqueeze(2)


def move(field, displacement):
    n, c, t, h, w = field.shape
    ys = torch.linspace(-1, 1, h, device=field.device, dtype=field.dtype)
    xs = torch.linspace(-1, 1, w, device=field.device, dtype=field.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    origin = torch.stack((xx, yy), -1)[None].expand(n * t, -1, -1, -1)
    delta = displacement.permute(0, 2, 3, 4, 1).reshape(n * t, h, w, 2)
    position = origin - delta * field.new_tensor([2 / (w - 1), 2 / (h - 1)])
    value = field.transpose(1, 2).reshape(n * t, c, h, w)
    def sample(grid):
        return F.grid_sample(value, grid, mode='bilinear', padding_mode='border', align_corners=True)
    change = sample(position) - sample(origin)
    return change.reshape(n, t, c, h, w).transpose(1, 2)


class PhaseRepair(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.hist = nn.Sequential(nn.Conv2d(44, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(24, 24, 3, padding=1), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(55, 40, 1), nn.SiLU(),
                                  nn.Conv2d(40, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 4, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, fields, center, details=False):
        if self.arm == 'history':
            fields = fields[:, :, [0, 1, 2, 3, 3, 2, 1]]
        n, c, _, t, h, w = fields.shape
        mean, scale = scale_fields(x)
        obs = (x - mean) / scale
        norm = (fields - mean[:, :, None]) / scale[:, :, None]
        prev = torch.cat((obs[:, :, -1:, None].expand(-1, -1, 7, 1, -1, -1), norm[:, :, :, :-1]), 3)
        hist = torch.cat((obs.asinh().flatten(1, 2), (mean/scale)[:, :, 0].asinh(), scale[:, :, 0].log()), 1)
        ctx = self.hist(hist)[:, None].expand(-1, t, -1, -1, -1)
        per_lead = lambda v: v.transpose(1, 3).reshape(n, t, -1, h, w)
        lead = torch.linspace(0, 1, t, device=x.device)[None, :, None, None, None].expand(n, -1, -1, h, w)
        feats = torch.cat((ctx, per_lead(norm.asinh()), per_lead((norm-prev).asinh()),
                           ((center-mean)/scale).asinh().transpose(1, 2), lead), 2)
        heads = self.head(feats.flatten(0, 1)).reshape(n, t, 4, h, w).transpose(1, 2)
        additive = scale * heads[:, :2]
        velocity = 0.65 * heads[:, 2:].tanh()
        path = 5 * (velocity.cumsum(2) / 5).tanh()
        other = scale * path if self.arm == 'direct' else move(center - mean, path)
        out = center + additive + other
        return (out, additive, other, path) if details else out
