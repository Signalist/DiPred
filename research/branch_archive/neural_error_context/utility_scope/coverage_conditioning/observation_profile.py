"""Compact observation-only coverage features for the signed neural readout."""

import torch

from coverage_splits import source_fold


PROFILES = ("zero", "coverage", "activity")
FEATURES = 4
CENTROIDS = 24


def fit_bank(x, salt):
    # Each spatial cell has its own diagonal scaling and compact reference.
    x = x.flatten(1, 2).transpose(0, 1).contiguous()
    mean = x.mean(1, keepdim=True)
    scale = x.std(1, keepdim=True, unbiased=False).clamp_min(.04)
    scaled = ((x - mean) / scale).clamp(-8., 8.)
    chosen = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(salt))[:CENTROIDS]
    centres = scaled[:, chosen].clone()
    for _ in range(8):
        rank = torch.cdist(scaled, centres).argmin(-1)
        bins = torch.nn.functional.one_hot(rank, CENTROIDS).to(scaled.dtype).transpose(1, 2)
        total = bins.sum(-1, keepdim=True)
        centres = torch.where(total > 0, (bins @ scaled) / total.clamp_min(1), centres)
    return dict(mean=mean, scale=scale, centres=centres)


def distance(x, bank):
    x = x.flatten(1, 2).transpose(0, 1).contiguous()
    z = (x - bank["mean"]) / bank["scale"]
    closest = torch.cdist(z.clamp(-8., 8.), bank["centres"]).topk(8, largest=False).values
    closest = closest / x.shape[-1] ** .5
    profile = torch.stack((closest[..., 0], closest[..., :4].mean(-1),
                           closest[..., 7] - closest[..., 0], z.square().mean(-1).sqrt()), -1)
    return profile.transpose(0, 1).unflatten(1, (4, 8))


def train_bank(context, meta):
    x = context[..., :19]
    folds = source_fold(meta)
    out = x.new_empty((*x.shape[:-1], FEATURES))
    banks = []
    for number in range(4):
        own = folds == number
        assert own.any() and not own.all()
        bank = fit_bank(x[~own], 1301 + number)
        out[own] = distance(x[own], bank)
        banks.append(bank)
    return banks, out


def normalize(values):
    return values.mean((0, 1, 2)), values.std((0, 1, 2), unbiased=False).clamp_min(.04)


def standardize(values, note):
    m, s = note
    return ((values - m) / s).clamp(-8, 8)


def profile(context, mode, reference):
    if mode == "zero":
        return torch.zeros_like(context[..., :FEATURES])
    if mode == "activity":
        return standardize(context[..., 14:18], reference["normalization"])
    x = context[..., :19]
    x = torch.stack([distance(x, b) for b in reference["banks"]]).mean(0)
    if mode == "displaced":
        x = x.roll((1, 2), dims=(1, 2))
    return standardize(x, reference["normalization"])


def observed_ctx(context, values):
    return torch.cat((context, values), -1)
