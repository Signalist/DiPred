"""A direct field and local rank-two corrections with the same neural outputs."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from material import ANCHOR, CONTEXT, HISTORY, QUERY, construct_query, pack_history

HERE = Path(__file__).resolve().parent
OUT = HERE / "screen"
ARMS = ("native_basis", "history_basis", "displaced_basis", "direct_field", "native_point")
BLOCKS = (1, 4, 5, 5, 5)
TILE_H, TILE_W = 8, 16
WIDTH = 16


def tiles(field):
    # [N,C,T,H,W] -> [N,tile_y,tile_x,C,T,tile_height,tile_width].
    n, c, t, h, w = field.shape
    return field.reshape(n, c, t, h//TILE_H, TILE_H, w//TILE_W, TILE_W).permute(0, 3, 5, 1, 2, 4, 6)


def field_from(blocks):
    n, h, w, c, t, _, _ = blocks.shape
    return blocks.permute(0, 3, 4, 1, 5, 2, 6).reshape(n, c, t, h*TILE_H, w*TILE_W)


def constrain(vector, radius):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (radius / norm.clamp_min(1e-12)).clamp(max=1.)


def orthogonal(raw):
    a, b = raw.unbind(-2)
    u = F.normalize(a, dim=-1, eps=1e-8)
    v = F.normalize(b - (u*b).sum(-1, keepdim=True)*u, dim=-1, eps=1e-8)
    return torch.stack((u, v), dim=-2)


def projection(basis, target):
    return ((basis*target.unsqueeze(-2)).sum(-1, keepdim=True)*basis).sum(-2)


def features(x, history, support, native=None, *, arm, proxy=None):
    if arm == "history_basis":
        if proxy is None:
            raise ValueError("history basis requires its independent history query")
        query = proxy
    else:
        if native is None:
            raise ValueError("native query required")
        query = native if arm != "displaced_basis" else history + (native-history).roll((TILE_H, TILE_W), (-2,-1))
    context, _, scale = pack_history(x, support)
    sequence = construct_query(x, query, history, scale)
    fluctuation = tiles(x-x.mean(2, keepdim=True)).flatten(3).square().mean(-1, keepdim=True)
    cap = .75*fluctuation.sqrt().clamp_min(5e-5)
    return context, sequence, cap


def inputs(bank, ids, arm):
    x, h, z = (bank[k][ids] for k in ("x", HISTORY, "support"))
    if arm == "history_basis":
        return features(x, h, z, arm=arm, proxy=bank["empirical"][ids])
    return features(x, h, z, bank["native"][ids], arm=arm)


class LocalBasis(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Conv2d(CONTEXT, WIDTH, 3, padding=1)
        self.window = nn.Conv2d(QUERY*20, WIDTH, 1)
        self.frame = nn.Conv2d(QUERY+WIDTH, WIDTH, 3, padding=1)
        self.mix = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        self.direction = nn.Conv2d(WIDTH, 4, 1)
        self.coefficient = nn.Conv2d(WIDTH, 2, 1)
        nn.init.zeros_(self.coefficient.weight)
        nn.init.zeros_(self.coefficient.bias)

    def forward(self, context, query, cap, arm):
        n, _, t, h, w = query.shape
        context = self.history(F.avg_pool2d(context, 2))
        window = self.window(F.avg_pool2d(query.flatten(1, 2), 2))
        shared = F.interpolate(F.silu(context+window).float(), (h, w), mode="bilinear", align_corners=False)
        packed_query = query.transpose(1, 2).reshape(n*t, QUERY, h, w)
        z = F.silu(self.frame(torch.cat((packed_query, shared.repeat_interleave(t, dim=0)), dim=1)))
        z = z+F.silu(self.mix(z))
        raw = self.direction(z).float().reshape(n, t, 4, h, w).transpose(1, 2)
        coefficients = self.coefficient(z).float().reshape(n, t, 2, h, w).transpose(1, 2)
        corrections, directions, actions, radii = [], [], [], []
        for q, c in zip(raw.split(BLOCKS, 2), coefficients.split(BLOCKS, 2)):
            q_tiles = tiles(q)
            size = 2*q.shape[2]*TILE_H*TILE_W
            directions_ = orthogonal(q_tiles.reshape(*q_tiles.shape[:3], 2, size))
            radius = cap*(size**.5)
            c = tiles(c).flatten(4)
            if arm == "direct_field":
                # Each scalar coefficient acts separately on each space-time coordinate.
                c = c.reshape(*c.shape[:4], 1, -1).expand(-1, -1, -1, -1, 2, -1).flatten(4)
            else:
                c = c.mean(-1, keepdim=True)
            action = constrain((directions_*c*radius.unsqueeze(-2)).sum(-2), radius)
            chunk = action.reshape(*action.shape[:3], 2, q.shape[2], TILE_H, TILE_W)
            corrections.append(field_from(chunk))
            directions.append(directions_)
            actions.append(action)
            radii.append(radius)
        return torch.cat(corrections, dim=2), directions, actions, radii
