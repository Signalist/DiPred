"""Signed queries and exact bilinear covariances on their compact supports."""

import numpy as np
import torch
from data import CONFIG

BOXES = [
    (region + "_" + age, (*rect, *leads))
    for region, rect in CONFIG["rectangles"].items()
    for age, leads in CONFIG["periods"].items()
] + list(CONFIG["new_queries"].items())
NAMES = [name for name, _ in BOXES] + ["Rlate-Llate", "Mlate-Mearly"]
PAIRS = [(5, 1), (3, 2)]


def patches(x):
    return [
        x[..., t:u, a:b, c:d].transpose(-3, -2).flatten(-2)
        for _, (a, b, c, d, t, u) in BOXES
    ]


def averages(x):
    return contrasts(torch.stack([v.mean((-1, -2)) for v in patches(x)], -1))


def contrasts(x):
    return torch.cat(
        [x] + [(x[..., i] - x[..., j]).unsqueeze(-1) for i, j in PAIRS], -1
    )


def rms(s):
    return torch.stack([v.square().mean((-1, -2)).sqrt() for v in patches(s)], -1)


def deviations(s, cy=None, tx=None, shrink=0.0):
    # Within-query nugget is diagonal in space/time. Registered contrast supports are disjoint.
    wp = [v.double() / 320 for v in patches(s)]
    var = torch.stack([v.square().sum((-1, -2)) for v in wp], -1)
    if cy is None:
        return torch.cat(
            [var] + [(var[..., i] + var[..., j]).unsqueeze(-1) for i, j in PAIRS], -1
        ).sqrt()
    cy, tx = cy.double(), tx.double()
    ids = []
    for _, (a, b, c, d, t, u) in BOXES:
        yi = torch.arange(a, b, device=s.device)
        ti = (
            64 * torch.arange(t, u, device=s.device)[:, None]
            + torch.arange(c, d, device=s.device)
        ).flatten()
        ids.append((yi, ti))

    def cov(i, j):
        y, t = ids[i]
        z, h = ids[j]
        col = tx[t[:, None], h]
        row = torch.stack([cy[(y + 32 * k)[:, None], z + 32 * k] for k in (0, 1)])
        return ((row @ wp[j] @ col.T) * wp[i]).sum((-1, -2))

    diag = torch.stack([cov(i, i) for i in range(len(ids))], -1)
    diag = (1 - shrink) * diag + shrink * var
    return (
        torch.cat(
            [diag]
            + [
                (diag[..., i] + diag[..., j] - 2 * (1 - shrink) * cov(i, j)).unsqueeze(
                    -1
                )
                for i, j in PAIRS
            ],
            -1,
        )
        .clamp_min(1e-24)
        .sqrt()
    )


def field_factors(params, kind, original=False):
    def get(k):
        mat = params[k].cuda().double()
        if original:
            return mat
        return (mat - 0.05 * torch.eye(len(mat), device=mat.device)) / 0.95

    if kind == "joint":
        return get("cy"), get("tx")
    return torch.kron(get("c"), get("y")), torch.kron(get("t"), get("x"))


def direct_deviations(s, p, kind):
    offset = rms(s).double()
    factors = p["direct"].to(s.device)
    share = factors.square().mean(-1, keepdim=True).sqrt()
    if kind in ("shared", "loo"):
        f = share.expand(-1, 8).clone()
        if kind == "loo":
            f[:, :6] = (
                (factors.square().sum(-1, keepdim=True) - factors.square()) / 5
            ).sqrt()
    else:
        f = torch.cat([factors, share.expand(-1, 2)], -1)
    sig = offset * f
    cov = p["direct_corr"].to(s.device)
    ds = []
    for i, j in PAIRS:
        cross = cov[:, i, j] * sig[..., i] * sig[..., j] if kind == "six" else 0.0
        ds.append(
            (sig[..., i].square() + sig[..., j].square() - 2 * cross)
            .clamp_min(1e-24)
            .sqrt()
        )
    result = torch.cat([sig, torch.stack(ds, -1)], -1)
    if kind in ("six", "task"):
        result[..., 6:8] = float("nan")
    if kind == "loo":
        result[..., 8:] = float("nan")
    return result
