"""Build matched observed-support representations from strict-prefix forecasts."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from episode_model import UNIT, coarse
from fit_predictor_span import project
from prepare_prefix_direction import CUTS, observed_examples

ARMS = ("projected", "raw_matched", "motion_matched", "location_mismatch", "absolute_matched")


def prefix_fields(proxy, history, cut):
    point, _, _ = observed_examples(proxy, history, cut)
    point = F.interpolate(point, size=(2, *history.shape[-2:]), mode="trilinear", align_corners=False)
    final = history[:, :, cut-1:cut]
    velocity_step = final - history[:, :, cut-2:cut-1]
    lead = history.new_tensor((1, 2)).view(1, 1, 2, 1, 1)
    return point, final, final + lead * velocity_step


def merge(fields):
    # Preserve the existing support order: all cutoffs for lead one, then lead two.
    return torch.stack(fields, dim=3).flatten(2, 3)


def energy(x):
    return x.square().sum(dim=(1, 3, 4), keepdim=True)


def match_energy(vector, reference):
    return vector * (energy(reference) / energy(vector).clamp_min(1e-20)).sqrt()


def encode(s):
    return torch.cat((s.flatten(1, 2).asinh(), s.norm(dim=1).asinh()), dim=1)


@torch.no_grad()
def representations(data, proxy, verify=False):
    raw, projected, motions = [], [], []
    history = data.past
    for cut in CUTS:
        point, last, trend = prefix_fields(proxy, history, cut)
        truth = history[:, :, cut:cut+2]
        d1, d2 = last - point, trend - point
        error = truth - point
        remainder = project(error, d1, d2)
        raw.append(coarse(error) / UNIT)
        projected.append(coarse(remainder) / UNIT)
        motions.append(coarse(truth - last) / UNIT)
        if verify:
            small = history[:4]
            changed = small.clone()
            changed[:, :, cut:] += .1
            # Use identical batch shapes so convolution algorithm selection cannot affect the audit.
            for original, altered in zip(prefix_fields(proxy, small, cut), prefix_fields(proxy, changed, cut)):
                assert torch.equal(original, altered)
            a, b = d1[:4].double(), d2[:4].double()
            expected = project(error[:4].double(), a, b)
            for actual in (error[:4].double() - a, error[:4].double() - b):
                torch.testing.assert_close(project(actual, a, b), expected, rtol=1e-6, atol=2e-6)
    raw, projected, motion = map(merge, (raw, projected, motions))
    fields = (projected, match_energy(raw, projected), match_energy(motion, projected),
              projected.roll(4, dims=-1), projected.abs())
    if verify:
        for value in fields:
            assert value.isfinite().all()
            torch.testing.assert_close(energy(value), energy(projected), rtol=1e-5, atol=1e-7)
    description = (energy(raw).flatten(1), energy(projected).flatten(1), energy(motion).flatten(1))
    return {arm: replace(data, sound=encode(x)) for arm, x in zip(ARMS, fields)}, description
