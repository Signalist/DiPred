"""Spatial, square codecs and gauge-invariant spectral operators."""

import torch
from torch import nn
from torch.nn import functional as F

from ..structured_residual.spectrum import describe
from .data import CFG

PATCH = CFG['patch']
WIDTH = 2 * PATCH * PATCH


def pack(frame):
    """[..., 2, 32, 64] -> [..., 32, 8, 16], one column per 4x4 patch."""
    return F.pixel_unshuffle(frame, PATCH)


def unpack(features):
    return F.pixel_shuffle(features, PATCH)


class SpatialMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(WIDTH, 48, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(48, WIDTH, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class Codec(nn.Module):
    """Learned spatial map with an unchanged representational dimension."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Identity() if variant == 'raw' else SpatialMap()
        self.decoder = nn.Identity() if variant == 'raw' else SpatialMap()
        if variant == 'random':
            self.encoder.requires_grad_(False)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


def project(x, rank=None, differentiate=False):
    """Project each feature field using its own top-k left eigenspace.

    Both the field and the projector contribute derivatives when requested.
    In poorly separated spectra, the inherited derivative safely drops the
    projector term, leaving the derivative through the projected field.
    """
    shape = x.shape
    x = x.reshape(-1, *shape[-3:])
    basis, _ = describe(x, patch=1, stride=1, k=rank or CFG['rank'], differentiate=differentiate)
    matrix = x.flatten(-2)
    projected = basis @ (basis.transpose(-2, -1) @ matrix)
    return projected.reshape(shape)


def decode_many(codec, z):
    return codec.decode(z.reshape(-1, *z.shape[-3:])).reshape(z.shape)
