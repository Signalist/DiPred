"""Exact Haar reconstruction and equally spaced spatial tiles at every scale."""

import torch

from probe_spatial_bands import BANDS, bands


def join(coefficients):
    coarse = coefficients[-1]
    for detail in reversed(coefficients[:-1]):
        x, y, xy = detail.chunk(3, dim=1)
        upper = torch.stack(((coarse+x+y+xy)*.5, (coarse-x+y-xy)*.5), dim=-1).flatten(-2)
        lower = torch.stack(((coarse+x-y-xy)*.5, (coarse-x-y+xy)*.5), dim=-1).flatten(-2)
        coarse = torch.stack((upper, lower), dim=-2).flatten(-3, -2)
    return coarse


def tile(field):
    n, c, t, h, w = field.shape
    return field.reshape(n, c, t, 4, h//4, 4, w//4).permute(0, 2, 3, 5, 1, 4, 6).flatten(4)


def untile(tiled, band):
    channel, height, width = band.shape[1], band.shape[3]//4, band.shape[4]//4
    return tiled.unflatten(-1, (channel, height, width)).permute(0, 4, 1, 2, 5, 3, 6).flatten(-4, -3).flatten(-2)


def dot(a, b):
    return (a*b).sum(-1, keepdim=True)


def demean(x):
    return x-x.mean(1, keepdim=True)


def norm(x):
    return dot(x, x).clamp_min(0).sqrt()


def unit(x):
    return x / norm(x).clamp_min(1e-12)


def energy(z):
    return z.square().sum((1, 3, 4))


def audit(field):
    b = bands(field)
    max_roundtrip = float((join(b)-field).abs().max())
    relative_power = float((sum(energy(u) for u in b)/energy(field).clamp_min(1e-15)-1).abs().max())
    assert max_roundtrip < 1e-6 and relative_power < 1e-5
    assert all(torch.equal(untile(tile(f), f), f) for f in b)
    return dict(roundtrip_error=max_roundtrip, relative_power_error=relative_power)
