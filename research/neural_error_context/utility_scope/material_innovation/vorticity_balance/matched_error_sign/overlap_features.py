"""Observed forecasts from different prefixes verified at identical target times."""
import torch
from torch.nn import functional as F

from ridge_data import SCALE

CUTS = (8, 12, 16)
MODES = ("aligned", "mistimed", "motion", "marginals")


@torch.no_grad()
def errors(x, helper):
    assert x.shape[1:] == (2, 20, 32, 64)
    by_cut = [helper.ff(x[:, :, :cut].contiguous()) for cut in CUTS]
    targets = x[:, :, 12:].unflatten(2, (2, 4))
    early = torch.stack([f[:, :, 4:8] for f in by_cut[:-1]], dim=2)
    recent = torch.stack([f[:, :, :4] for f in by_cut[1:]], dim=2)
    old, young = targets - early, targets - recent
    assert torch.allclose(old - young, recent - early, atol=2e-7, rtol=2e-6)
    motion = x[:, :, 11:].diff(dim=2).unflatten(2, (2, 4))
    motion = motion - motion.mean(3, keepdim=True) + old.mean(3, keepdim=True)
    axis = (1, 3, 4, 5)
    shared_rms = lambda a: a.square().mean(axis, keepdim=True).sqrt()
    motion = motion * (shared_rms(old) / shared_rms(motion).clamp_min(1e-8))
    return old, young, motion


def products(older, newer):
    a, b = older / SCALE, newer / SCALE
    sign_a, sign_b = (x.tanh() for x in (a, b))
    similarity = sign_a * sign_b
    return torch.cat((similarity, 0.5 * (a + b).asinh() * similarity.relu(),
                      (a - b).abs().log1p()), dim=1)


def summarize(a):
    """Retain both four-frame support windows and resolve the action's 8x8 tiles."""
    a = F.avg_pool3d(a.flatten(2, 3), (1, 8, 8))
    return a.unflatten(2, (2, 4)).mean(3).flatten(1, 2).unsqueeze(2).expand(-1, -1, 5, -1, -1)


def representations(old, young, motion):
    marginal = torch.cat([summarize((t / SCALE).asinh())
                          for t in (old, young, old.abs(), young.abs())], dim=1)
    controls = {
        "aligned": old,
        "mistimed": old.roll(2, dims=3),
        "motion": motion,
    }
    interaction = {key: summarize(products(o, young)) for key, o in controls.items()}
    interaction["marginals"] = torch.zeros_like(interaction["aligned"])
    return {key: torch.cat((marginal, interaction[key]), dim=1) for key in MODES}
