"""Rebuild a corrector's exposed query using a specified issued point and Native field."""

from dataclasses import replace

import numpy as np
import torch

from episode_model import UNIT, basis_context, coarse
from prepare_prefix_direction import common_observed

SHIFT = 16
PHASE = .45
QUERY_MODES = {"no_native_query", "matched_query_replaced"}


def with_fields(profile, x, rate, point, native, history):
    elapsed = x.new_tensor((.02, .04))[rate.long() - 1, None] * torch.arange(
        1, 21, device=x.device, dtype=x.dtype
    )
    current = basis_context(coarse(common_observed(x, rate)), coarse(point), elapsed)
    residuals = coarse(torch.cat((native - point, history - point), dim=1))
    return replace(profile, current=current, explicit=(residuals / UNIT).asinh(), anchor=point)


def pairs(meta):
    key = ["file", "boundary"]
    if "medium" in meta:
        key.insert(0, "medium")
    lookup = meta.assign(row=np.arange(len(meta))).pivot(
        index=key, columns="rate", values="row"
    ).dropna()
    return tuple(lookup.get(k, np.array([], dtype=int)).astype(int).tolist() for k in (1, 2))


def clock_delta(field, history, fast, slow):
    relative = field - history
    swap = relative[slow, :, :10] - relative[fast, :, 1::2]
    full = torch.zeros_like(relative)
    full[fast, :, 1::2] = swap
    full[fast, :, 0] = .5 * swap[:, :, 0]
    full[fast, :, 2::2] = .5 * (swap[:, :, 1:] + swap[:, :, :-1])
    full[slow, :, :10] = -swap
    full[slow, :, 10] = -.5 * swap[:, :, -1]
    return full


def phase_delta(field, history):
    relative = field - history
    return PHASE * (relative.roll(5, dims=2) - relative)


def forward(net, profile, ids, arm):
    query = "response_history_query" if arm in QUERY_MODES else "response_signed"
    return net(*profile.view(ids, query), "response_parallel")


@torch.inference_mode()
def predict(net, profile, arm):
    return torch.cat([
        forward(net, profile, rows, arm)[0]
        for rows in torch.arange(len(profile)).split(8)
    ])
