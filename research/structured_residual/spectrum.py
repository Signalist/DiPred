from functools import lru_cache
from itertools import permutations

import torch
from torch.nn import functional as F

from .core import CONFIG


def patch_matrix(field, patch=4, stride=4):
    """[..., C, H, W] to [..., C*patch*patch, locations]."""
    shape = field.shape
    patches = F.unfold(field.reshape(-1, *shape[-3:]), patch, stride=stride)
    return patches.reshape(*shape[:-3], *patches.shape[-2:])


def describe(field, patch=4, stride=4, k=4, differentiate=False, individual=False):
    """Left patch SVD via eigendecomposition of R R^T, with an explicit gradient."""
    matrix = patch_matrix(field, patch, stride)
    gram = matrix @ matrix.transpose(-1, -2) / matrix.size(-1)
    with torch.no_grad():
        eig, axes = torch.linalg.eigh(gram.detach())
        eig = eig.flip(-1).clamp_min(0)
        axes = axes.flip(-1)
        primary = axes[..., :k]
        top = eig[..., :k]
        energy = eig.sum(-1)
        fractions = eig / energy.clamp_min(torch.finfo(energy.dtype).tiny)[..., None]
        participation = energy.square() / eig.square().sum(-1).clamp_min(1e-30)
        effective_rank = (-torch.xlogy(fractions, fractions).sum(-1)).exp()
        gaps = (top - eig[..., 1:k + 1]) / top[..., :1].clamp_min(1e-30)
        rms = (energy / matrix.size(-2)).sqrt()
        sub_ok = (rms >= CONFIG['min_rms']) & (gaps[..., -1] >= CONFIG['min_relative_gap'])
        mode_ok = sub_ok & (gaps.amin(-1) >= CONFIG['min_relative_gap'])
        stats = dict(energy=fractions[..., :k].sum(-1), effective_rank=effective_rank,
                     participation=participation, rms=rms, cutoff_gap=gaps[..., -1],
                     internal_gap=gaps[..., :-1].amin(-1) if k > 1 else gaps[..., -1],
                     sub_ok=sub_ok, mode_ok=mode_ok)
    if differentiate:
        # First differential of the symmetric eigenvectors. For a projector loss,
        # only components orthogonal to the selected subspace contribute.
        # Mask invalid samples before taking reciprocals. The forward axes are exact.
        first = 0 if individual else k
        complement = axes[..., first:]
        gap = top.unsqueeze(-2) - eig[..., first:, None]
        valid = (mode_ok if individual else sub_ok)[..., None, None] & gap.ne(0)
        inverse = torch.where(valid, torch.where(valid, gap, 1).reciprocal(), 0)
        tangent = complement.transpose(-1, -2) @ (gram - gram.detach()) @ primary
        primary = primary + complement @ (tangent * inverse)
    return primary, stats


@lru_cache(maxsize=None)
def assignments(k, device):
    return torch.tensor(list(permutations(range(k))), device=device)


def similarities(left, right, individual):
    overlaps = (left.transpose(-1, -2) @ right).square()
    k = overlaps.size(-1)
    if not individual:
        return overlaps.sum(dim=(-2, -1)) / k
    with torch.no_grad():
        # Resolve the discrete assignment outside autograd; backpropagate its score.
        order = assignments(k, overlaps.device)
        scores = overlaps.detach()[..., torch.arange(k, device=overlaps.device), order].sum(-1)
        winning = order[scores.argmax(-1)]
    return overlaps.gather(-1, winning.unsqueeze(-1)).squeeze(-1).mean(-1)


def regularizer(correction, kind, order):
    """Operate on all 20 complete output corrections using physical units."""
    if kind == 'time':
        return correction.index_select(2, order).diff(dim=2).square().mean(), 1.
    config = CONFIG
    mode = kind == 'mode'
    basis, stats = describe(correction.transpose(1, 2),
                            config['patch'], config['stride'], config['rank'],
                            differentiate=True, individual=mode)
    basis = basis.index_select(1, order)
    active = stats['mode_ok' if mode else 'sub_ok'].index_select(1, order)
    valid = active[:, :-1] & active[:, 1:]
    distance = 1 - similarities(basis[:, :-1], basis[:, 1:], mode)
    loss = (distance * valid).sum() / valid.sum().clamp_min(1)
    return loss, valid.float().mean().detach()
