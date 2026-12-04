"""Legal sample-specific coordinates for the two-component velocity field."""
import math
from pathlib import Path

import torch
from torch import nn
from state_data import UNIT, unpack

ROOT = Path(__file__).resolve().parent
K = 4
LEADS = 20


def flatten_time(field):
    return field.transpose(1, 2).flatten(2)


def basis_from(field, rank=K):
    # Only a 20 x 20 eigensystem. Degenerate zero-energy modes contribute zero.
    x = flatten_time(field - field.mean(2, keepdim=True)).double()
    values, vectors = torch.linalg.eigh(x @ x.transpose(1, 2))
    values = values.flip(1)[:, :rank]
    temporal = vectors.flip(2)[:, :, :rank].transpose(1, 2)
    positive = values > values[:, :1].clamp_min(1.e-25) * 1.e-10
    spatial = (temporal @ x) / values.clamp_min(1.e-25).sqrt().unsqueeze(2)
    # The largest temporal coefficient fixes sign without using a future label.
    sign = temporal.gather(2, temporal.abs().argmax(2, keepdim=True)).sign()
    return (spatial * sign * positive.unsqueeze(2)).float()


def coefficients(field, basis):
    flat = flatten_time(field)
    if basis is None:
        return flat.transpose(1, 2)
    return ((basis.double() @ flat.double().transpose(1, 2)) / math.sqrt(flat.size(2))).to(flat.dtype)


def physical(code, basis):
    flat = code.transpose(1, 2)
    if basis is not None:
        flat = ((flat.double() @ basis.double()) * math.sqrt(basis.size(-1))).to(flat.dtype)
    return (UNIT * flat.reshape(-1, LEADS, 2, 32, 64)).transpose(1, 2)


def observations(x, b, raw, basis, std):
    h = x.mean(2, keepdim=True)
    streams = [(x-h)/UNIT, (b-h)/UNIT]
    streams += [unpack(raw[..., start:start+32]) * std / UNIT for start in (256, 288)]
    # Two alternative external streams of identical size: opposite component
    # of the observed and forecast fluctuations, in the same spatial coordinates.
    streams += [v.flip(1) for v in streams[:2]]
    return torch.stack([coefficients(v, basis) for v in streams], dim=-2)


class Readout(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(80, width), nn.SiLU(), nn.Linear(width, LEADS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, series, mode='full'):
        hist, native, first, second = series.unbind(-2)[:4]
        if mode == 'external':
            first, second = series.unbind(-2)[4:]
        elif mode == 'mean_history':
            hist = hist.mean(-1, keepdim=True).expand_as(hist)
        elif mode == 'last_only':
            hist = hist[..., -1:].expand_as(hist)
        elif mode == 'norms':
            streams = [v.square().mean(-1, keepdim=True).sqrt().expand_as(v)
                       for v in (hist, native, first, second)]
            return self.net(torch.cat(streams, -1))
        elif mode == 'current':
            # All 20 outputs retain their own explicit native coefficient only.
            shape = list(hist.shape) + [LEADS]
            parts = [hist.unsqueeze(-2).expand(shape),native.unsqueeze(-1).expand(shape),
                     first.unsqueeze(-2).expand(shape),second.unsqueeze(-2).expand(shape)]
            return self.net(torch.cat(parts, -1)).diagonal(dim1=-2, dim2=-1)
        elif mode != 'full':
            raise ValueError(mode)
        return self.net(torch.cat([hist, native, first, second], -1))
