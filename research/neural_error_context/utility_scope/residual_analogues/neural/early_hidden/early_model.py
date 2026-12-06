"""Matched legal representations for predicting residuals after the fixed midpoint."""

import torch

from band_basis import norm, tile
from detail_state import VELOCITY_UNIT, encode_inputs, haar_pack
from stage_directions import BASE, group, step
from stage_state import _reshape, common_span, decode

ARMS = ("final_only", "early_clean", "early_hidden", "hidden_shift", "hidden_final", "parallel_hidden")


def midpoint(bank):
    return .5 * (bank[BASE] + bank["ordinary_logit"])


def cue_directions(bank, arm):
    b, x = bank["native"], bank["x"]
    four = step(b, x, 4)
    if arm == "final_only":
        return step(b, x, 1), four
    hidden = bank["hidden99"]
    last = {
        "early_clean": four,
        "early_hidden": hidden,
        "hidden_shift": hidden.roll((8, 16), dims=(-2, -1)),
        "hidden_final": bank["hidden0"],
        "parallel_hidden": hidden,
    }
    return bank["clean99"] - b, last[arm]


def inputs(bank, arm):
    evidence, shared = encode_inputs(bank, "state_native")
    b = bank["native"]
    radius = norm(group(tile(b - midpoint(bank))))
    features = []
    for v in cue_directions(bank, arm):
        compact = group(tile(v))
        matched = compact * radius / norm(compact).clamp_min(1e-10)
        physical = _reshape(matched, b)
        features.append((haar_pack(physical) / VELOCITY_UNIT).asinh())
    return evidence, torch.cat((shared, *features), dim=1)


def correction(model, bank, arm):
    x, b = inputs(bank, arm)
    coefficients, state = model(x, b, arm == "parallel_hidden")
    return decode(coefficients, common_span(bank)), state
