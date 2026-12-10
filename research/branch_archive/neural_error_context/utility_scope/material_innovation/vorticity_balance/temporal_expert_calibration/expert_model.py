"""Local error attention and an unrestricted velocity readout beyond coverage experts."""

import math
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from local_context_operator import SCALE, pool
from regime_data import moments, spread


MODES = ("signed", "blank", "absolute", "mismatch", "convex_attention")


def simplex_fit(gram):
    """Solve the quadratic mixture objective on all faces of a small simplex."""
    gram = gram.double()
    k = gram.shape[-1]
    if gram.shape[-2] != k:
        raise ValueError("expected square gram matrices")
    candidates = []
    for n in range(1, k + 1):
        for face in combinations(range(k), n):
            index = list(face)
            local = gram[..., index, :][..., index]
            regularized = local + torch.eye(n, device=gram.device, dtype=gram.dtype) * 1e-12
            ones = torch.ones_like(local[..., :, :1])
            inverse = torch.linalg.solve(regularized, ones).squeeze(-1)
            point = inverse / inverse.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            point = torch.where(point.min(dim=-1, keepdim=True).values >= -1e-10, point, torch.nan)
            p = gram.new_zeros((*gram.shape[:-2], k))
            p[..., index] = point
            candidates.append(p)
    votes = torch.stack(candidates, dim=-2)
    cost = torch.einsum("...fk,...kl,...fl->...f", votes, gram, votes)
    best = torch.nan_to_num(cost, nan=float("inf")).argmin(dim=-1, keepdim=True)
    fit = votes.gather(-2, best.unsqueeze(-1).expand(*best.shape, k)).squeeze(-2)
    fit = fit.clamp_min(0)
    return fit / fit.sum(dim=-1, keepdim=True)


def calibrate(points, targets, rates):
    """One OOF mixture per cadence and one stronger time-varying static comparator."""
    all_frames, per_frame = [], []
    for rate in (1, 2):
        delta = (points[rates.eq(rate)] - targets[rates.eq(rate)].unsqueeze(1)).double()
        assert len(delta) > 0
        # Every fitted source trajectory has the same number of mixed time slots.
        gram = torch.einsum("nacthw,nbcthw->tab", delta, delta) / (delta.shape[0] * 2 * 32 * 64)
        all_frames.append(simplex_fit(gram.mean(dim=0)))
        per_frame.append(simplex_fit(gram))
    return torch.stack(all_frames).float(), torch.stack(per_frame).float()


def project_out(field, points):
    """Remove local span along the two independent expert contrasts."""
    a = points[:, 0] - points[:, 2]
    b = points[:, 1] - points[:, 2]

    def projection(q, direction):
        power = moments(direction, direction)
        strength = moments(q, direction) / power.clamp_min(1e-12)
        return spread(strength) * direction

    b = b - projection(b, a)
    return field - projection(field, a) - projection(field, b)


def cadence_weights(static, rates):
    return static[rates - 1, :, None, None, None]


def mix(points, weights):
    return (points * weights.unsqueeze(2)).sum(dim=1)


def direct_features(features, members):
    q = features[-1]
    d = members - members.mean(dim=1, keepdim=True)
    spatial = pool(d.flatten(0, 1)).unflatten(0, (len(q), 3)).flatten(1, 2)
    return torch.cat((q, (spatial / SCALE).asinh()), dim=1)


class ErrorAttention(nn.Module):
    """Learn which in-observation errors to use at each physical forecast frame."""

    def __init__(self):
        super().__init__()
        self.query = nn.Conv3d(18, 12, kernel_size=3, padding=1)
        self.key = nn.Conv3d(8, 6, kernel_size=1)
        self.address = nn.Conv3d(12, 6, kernel_size=1)
        self.values = nn.Conv3d(2, 8, kernel_size=1, bias=False)
        self.decode = nn.Sequential(nn.Conv3d(20, 12, kernel_size=3, padding=1), nn.SiLU(),
                                    nn.Conv3d(12, 5, kernel_size=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, history, errors, current, points, weights, mode):
        if mode == "absolute":
            errors = errors.abs()
        elif mode == "mismatch":
            errors = errors.roll(shifts=4, dims=2)
        elif mode == "blank":
            errors = torch.zeros_like(errors)
        q = F.silu(self.query(current))
        attention = torch.einsum("ncthw,ncshw->ntshw", self.address(q), self.key(history)) / math.sqrt(6)
        context = torch.einsum("ntshw,ncshw->ncthw", attention.softmax(dim=2), self.values(errors))
        scores = F.interpolate(self.decode(torch.cat((q, context), dim=1)), size=(20, 32, 64),
                               mode="trilinear", align_corners=True)
        logits, change = scores[:, :3], scores[:, 3:]
        weight = (weights.log() + logits).softmax(dim=1)
        conditional = mix(points, weight)
        novel = project_out(SCALE * change, points)
        if mode == "convex_attention":
            novel = novel * 0
        return conditional + novel, context, weight, novel
