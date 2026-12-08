"""Measure offline half-sphere ceilings under the same 4x4 action energy."""

import torch

from dictionary_head import ARMS, EPS, energy, expand, tiles
from fit_predictor_span import project

RANK_TOL = 1e-10


def inner(x, y):
    return tiles((x*y).sum(1, keepdim=True))


def subtract(x, unit):
    return x - expand(inner(x, unit))*unit


def basis_projection(library, error, axis, d1, d2):
    q = []
    projection = torch.zeros_like(error)
    for k in range(library.shape[2]):
        physical = library[:, :, k:k+1].expand_as(error)
        v = subtract(project(physical, d1, d2), axis)
        for _ in range(2):
            for previous in q:
                v = subtract(v, previous)
        norm = energy(v)
        usable = expand(norm > RANK_TOL)
        direction = torch.where(usable, v/expand(norm.clamp_min(RANK_TOL).sqrt()), 0)
        q.append(direction)
        projection += expand(inner(direction, error))*direction
    return projection, torch.stack([energy(v) > .5 for v in q]).sum(0)


@torch.inference_mode()
def ceiling(item, y, mask=None):
    """Use only complete valid tiles when a facility mask is supplied."""
    data = item.base.fine.data
    anchor = data.centers[:, 0]
    fields = {f"oracle_{kind}": [] for kind in (*ARMS[:3], "free_tangent", "full_patch")}
    ranks = {name: [] for name in ARMS[:3]}
    coverage = []
    for i in torch.arange(len(item), device=y.device).split(4):
        e = (y[i] - anchor[i]).double()
        action = item.action[i].double()
        squared = energy(action)
        axis = action/expand(squared.clamp_min(EPS).sqrt())
        d1 = data.direction[i].double()
        d2 = (data.native[i] - data.centers[i, 1]).double()
        use = squared > EPS
        if mask is not None:
            use &= tiles(mask[i].double()).eq(1)
            e = torch.where(mask[i], e, 0)
        axial = expand(inner(e, axis).clamp_min(0))*axis
        options = {}
        for kind, library in zip(ARMS[:3], item.direction):
            options[kind], rank = basis_projection(library[i].double(), e, axis, d1, d2)
            ranks[kind].append(torch.where(use, rank, 0).cpu())
        options["free_tangent"] = subtract(project(e, d1, d2), axis)
        options["full_patch"] = subtract(e, axis)
        for kind, orthogonal in options.items():
            candidate = axial + orthogonal
            candidate_energy = energy(candidate)
            updated = candidate*expand((squared/candidate_energy.clamp_min(EPS)).sqrt())
            updated = torch.where(expand(use & (candidate_energy > EPS)), updated, action)
            # The original action is feasible, including on a fully degenerate tile.
            improved = energy(e-updated) <= energy(e-action)
            updated = torch.where(expand(improved), updated, action)
            torch.testing.assert_close(energy(updated), squared, atol=2e-14, rtol=2e-9)
            fields[f"oracle_{kind}"].append((anchor[i]+updated.to(anchor)).cpu())
        coverage.append(use.cpu())
    return {name: torch.cat(v) for name, v in fields.items()}, {
        name: torch.cat(v) for name, v in ranks.items()}, torch.cat(coverage)
