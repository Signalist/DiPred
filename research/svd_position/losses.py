"""Spectral objectives with an explicit first differential for each active tap."""
import json
from pathlib import Path

import torch

from research.residual_20to20.models import pack
from research.structured_residual.spectrum import similarities

PROTOCOL = json.loads((Path(__file__).parent / 'protocol.json').read_text())
RANK = PROTOCOL['rank']
MIN_GAP = PROTOCOL['min_gap']
MIN_RMS = PROTOCOL['min_rms']
ARMS = {
    'P1-tail': (1, 'tail'), 'P1-sub': (1, 'sub'), 'P1-teacher': (1, 'match'),
    'P2-tail': (2, 'tail'), 'P2-sub': (2, 'sub'), 'P2-teacher': (2, 'match'),
    'P3-spectrum': (3, 'match'), 'P3-sub': (3, 'sub'),
    'P4-spectrum': (4, 'match'), 'P5-energy': (5, 'energy'),
}


def physical_patches(x):
    n, _, t, _, _ = x.shape
    return pack(x.transpose(1, 2).flatten(0, 1)).unflatten(0, (n, t))


def eigensystem(field, projector=False):
    matrix = field.flatten(-2)
    gram = (matrix @ matrix.transpose(-1, -2)) / matrix.size(-1)
    with torch.no_grad():
        power, basis = torch.linalg.eigh(gram.detach())
        basis = basis.flip(-1)
        power = power.flip(-1).clamp_min(0.)
        energy = power.sum(-1)
        gap = (power[..., RANK-1] - power[..., RANK]) / power[..., 0].clamp_min(1e-20)
        rms = (energy / power.size(-1)).sqrt()
        active = (rms >= MIN_RMS) & (gap >= MIN_GAP)
    tangent = gram - gram.detach()
    delta = tangent @ basis
    values = power + (basis * delta).sum(-2)
    primary = basis[..., :RANK]
    if projector:
        rest = basis[..., RANK:]
        separation = power[..., None, :RANK] - power[..., RANK:, None]
        denominator = torch.where(active[..., None, None], separation, 1.)
        derivative = (rest.transpose(-1, -2) @ delta[..., :RANK]) / denominator
        primary = primary + rest @ (derivative * active[..., None, None])
    return values.clamp_min(0), primary, {'gap': gap, 'rms': rms, 'active': active}


def fractions(power):
    return power / power.sum(-1, keepdim=True).clamp_min(1e-12)


def signature(field):
    power, _, _ = eigensystem(field)
    return (fractions(power) + 1e-8).sqrt()


def penalty(field, kind, target=None):
    if kind == 'time':
        objective = field.diff(dim=1).square().mean()
        return objective, {}
    power, basis, info = eigensystem(field, projector=(kind == 'sub'))
    prob = fractions(power)
    top = prob[..., :RANK].sum(-1)
    active = info['active']
    if kind == 'match':
        objective = ((prob + 1e-8).sqrt() - target).square().sum(-1).mean()
        mask = info['rms'] >= MIN_RMS
    elif kind == 'tail':
        objective = prob[..., RANK:].sum(-1).mean()
        mask = info['rms'] >= MIN_RMS
    elif kind == 'energy':
        # Physical mean squared contribution of the k largest error modes.
        objective = power[..., :RANK].sum(-1).mean() / power.size(-1)
        mask = info['rms'] >= MIN_RMS
    elif kind == 'sub':
        mask = active[:, :-1] & active[:, 1:]
        distance = 1. - similarities(basis[:, :-1], basis[:, 1:], False)
        objective = (distance * mask).sum() / mask.sum().clamp_min(1)
    else:
        raise ValueError(kind)
    stats = {
        'sigma_mean': power.detach().sqrt().flatten(0, 1).mean(0),
        'rank': (-torch.xlogy(prob, prob).sum(-1)).exp().masked_fill(info['rms'] == 0, 0).mean(),
        'gap': info['gap'].mean(),
        'top_energy': top.mean(),
        'absolute_energy': power.detach().mean(),
        'rms': info['rms'].mean(),
        'coverage': mask.float().mean(),
        'weak_or_collapsed': (info['rms'] < MIN_RMS).float().mean(),
        'degenerate_gap': (info['gap'] < MIN_GAP).float().mean(),
    }
    return objective, {key: value.detach() for key, value in stats.items()}
