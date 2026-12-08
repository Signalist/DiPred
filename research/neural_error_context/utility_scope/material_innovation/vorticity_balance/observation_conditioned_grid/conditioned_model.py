"""Use only observed velocity and its backtests to condition a projected neural corrector."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT
from fit_predictor_span import project
from residual_coordinates import previous_clock

ARMS = ("conditioned", "motion_fingerprint", "within_medium_shuffle", "clock_only", "medium_oracle")
HISTORY_DIM = 14
CONTEXT_DIM = HISTORY_DIM + 12


def power(x):
    return x.square().mean(dim=(-3, -2, -1))


def log_ratio(numerator, denominator):
    return (numerator.clamp_min(1e-8) / denominator.clamp_min(1e-8)).log()


def correlation(x, y):
    return (x*y).mean(dim=(-3, -2, -1)) / (power(x)*power(y)).clamp_min(1e-16).sqrt()


def lowpass(x):
    low = F.avg_pool3d(x, kernel_size=(1, 4, 4))
    return low.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1)


def velocity_fingerprint(past):
    x = past / UNIT
    average = x.mean(dim=2, keepdim=True)
    dynamic = x-average
    step = x.diff(dim=2)
    high = step-lowpass(step)
    variation = power(dynamic)
    mean_var = power(average-average.mean(dim=(-2, -1), keepdim=True))
    return torch.cat((
        variation.clamp_min(1e-8).log(),
        log_ratio(mean_var, variation),
        log_ratio(power(dynamic-lowpass(dynamic)), variation),
        log_ratio(power(step), variation),
        log_ratio(power(high), power(step)),
        correlation(step[:, :, :-1], step[:, :, 1:]),
        log_ratio(power(step[:, :, -3:]), power(step[:, :, :3])),
    ), dim=1)


def signed_support(encoded):
    return encoded[:, :12].sinh().unflatten(1, (2, 6))


def error_fingerprint(x):
    level = power(x).clamp_min(1e-8)
    volume = level.sqrt()
    spatial_mean = x.mean(dim=(-2, -1))
    return torch.cat((
        level.log(),
        spatial_mean.mean(dim=-1)/volume,
        log_ratio(power(x[:, :, 3:]), power(x[:, :, :3])),
        correlation(x[:, :, :3], x[:, :, 3:]),
        correlation(x[:, :, 1:3], x[:, :, :2]),
        correlation(x[:, :, 4:6], x[:, :, 3:5]),
    ), dim=1)


@torch.no_grad()
def describe(past, errors, movement):
    v = velocity_fingerprint(past)
    error, motion = map(signed_support, (errors, movement))
    reference = error.square().mean(dim=(1, 3, 4), keepdim=True)
    energy = motion.square().mean(dim=(1, 3, 4), keepdim=True).clamp_min(1e-12)
    matched = motion * (reference/energy).sqrt()
    f = torch.cat((v, error_fingerprint(error)), dim=1)
    placebo = torch.cat((v, error_fingerprint(matched)), dim=1)
    assert f.shape == placebo.shape == (len(past), CONTEXT_DIM)
    assert f.isfinite().all() and placebo.isfinite().all()
    return f, placebo


def normalize(stats, values):
    return ((values-stats[0])/stats[1]).clamp(-6, 6)


def permute_files(meta):
    """Keep the exact feature distribution per medium and cadence."""
    donor = np.arange(len(meta))
    for _, indices in meta.groupby(["medium", "rate"], sort=True).indices.items():
        ordered = sorted(indices, key=lambda i: (meta.file.iat[i], meta.boundary.iat[i]))
        counts = meta.file.iloc[ordered].value_counts()
        shift = int(counts.max())
        if len(counts) > 1 and 2*shift <= len(ordered):
            donor[ordered] = np.roll(ordered, shift)
            assert (meta.file.iloc[ordered].to_numpy() != meta.file.iloc[donor[ordered]].to_numpy()).all()
    return donor


@dataclass
class Prepared:
    fine: object
    normalized: torch.Tensor
    motion: torch.Tensor
    donors: torch.Tensor
    medium: torch.Tensor

    def __len__(self):
        return len(self.fine)

    def context(self, indices, arm):
        if arm == "conditioned":
            features = self.normalized[indices]
        elif arm == "motion_fingerprint":
            features = self.motion[indices]
        elif arm == "within_medium_shuffle":
            features = self.normalized[self.donors[indices]]
        else:
            features = torch.zeros_like(self.normalized[indices])
            if arm == "medium_oracle":
                features[:, 0] = self.medium[indices]
        rate = self.fine.data.rates[indices].float()
        return torch.cat((features, (rate-1.5).unsqueeze(-1)), dim=1)


def prepare(fine, fingerprints, scale, meta=None):
    aligned, motion = (normalize(scale, t) for t in fingerprints)
    if meta is None:
        donors = np.arange(len(aligned))
        medium = aligned.new_zeros(len(aligned))
    else:
        donors = permute_files(meta)
        medium = aligned.new_tensor(np.where(meta.medium.eq("measured"), -1., 1.))
    return Prepared(fine, aligned, motion, torch.as_tensor(donors, device=aligned.device), medium)


class ConditionedReadout(ActualPredictorReadout):
    def __init__(self):
        super().__init__()
        self.modulation = nn.Sequential(nn.Linear(CONTEXT_DIM+1, 24), nn.SiLU(), nn.Linear(24, 40))

    def forward(self, q, support, rates, context):
        q = self.query(q)
        support = self.past(support).unsqueeze(2).expand(-1,-1,q.shape[2],-1,-1)
        state = self.join(torch.cat((q, previous_clock(q,rates), support), dim=1))
        scale, offset = self.modulation(context).tanh().chunk(2, dim=1)
        adjusted = state * (1+.5*scale[:, :, None, None, None]) + .2*offset[:, :, None, None, None]
        lifted = F.interpolate(self.readout(adjusted), size=(20,32,64), mode="trilinear", align_corners=False)
        return lifted*UNIT, adjusted


def issued(model, item, index, arm):
    q, sound, rate, anchor, direction = item.fine.reading(index, 0, "pooled_free")
    adjustment, hidden = model(q, sound, rate, item.context(index, arm))
    native = item.fine.native[index]-item.fine.centers[index,1]
    result = project(adjustment, direction, native)
    return anchor+result, result, hidden


@torch.inference_mode()
def predict(model, item, arm):
    device = item.normalized.device
    result = [issued(model,item,ix,arm)[:2] for ix in torch.arange(len(item),device=device).split(8)]
    return tuple(torch.cat(component) for component in zip(*result))
