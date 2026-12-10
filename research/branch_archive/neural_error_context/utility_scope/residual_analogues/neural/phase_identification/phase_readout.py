"""Learn local time-coordinate corrections using only the issued tape and observed hindcasts."""

import torch
from torch import nn
from torch.nn import functional as F

from phase_directions import adjacent, dot, field, shift, vectors
from projected_phase import CUTS, gather_order

ARMS = ("phase", "position_control", "time_control", "history_query", "even_control")
WIDTH = 20


def local_rms(v):
    return v.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()


def cosine(v, r):
    return dot(v, r) / (dot(v, v) * dot(r, r)).clamp_min(1e-24).sqrt()


def estimate(residual, direction):
    return (dot(residual, direction) / dot(direction, direction).clamp_min(1e-12)).clamp(-4, 4) / 4


def backwards(values, boundary):
    return values - torch.cat((boundary, values[:, :, :-1]), dim=2)


def features(bank):
    """The inputs have no future targets or identifiers from the dataset index."""
    x, point, raw, proxy, errors = (bank[k] for k in ("x", "simple_refit", "native", "empirical", "support"))
    last = x[:, :, -1:]
    direction, even = adjacent(last, point)
    obs_motion = vectors(x[:, :, 1:] - x[:, :, :-1])
    scale = obs_motion.square().mean(dim=(3, 4), keepdim=True).sqrt().clamp_min(5e-5)
    last_motion = obs_motion[:, :, :, -4:].mean(dim=3, keepdim=True)
    anchored = vectors(point - last)
    step = vectors(backwards(point, last))
    horizon = torch.linspace(.05, 1., 20, device=x.device).reshape(1, 1, 1, 20, 1)
    horizon = horizon.expand(len(x), 4, 4, -1, -1)
    common = torch.cat(((local_rms(step) / scale).log1p(), (local_rms(direction) / scale).log1p(),
                        (local_rms(even) / scale).log1p(), cosine(step, last_motion), cosine(anchored, last_motion),
                        (local_rms(anchored) / scale).log1p(), horizon), dim=-1)

    def current(query):
        advance = vectors(backwards(query, last))
        disagreement = vectors(query - point)
        return torch.cat((common, (local_rms(advance) / scale).log1p(),
                          (local_rms(disagreement) / scale).log1p(), cosine(advance, direction),
                          cosine(advance, last_motion), estimate(disagreement, direction),
                          estimate(disagreement, even)), dim=-1)

    observed = torch.cat(((local_rms(obs_motion) / scale).log1p(), cosine(obs_motion, last_motion)), dim=-1)
    phase_data = []
    for start, error in zip(CUTS, errors.split(4, dim=2)):
        anchor = x[:, :, start - 1:start]
        truth = x[:, :, start:start + 4]
        issued = truth - error
        odd_short, even_short = adjacent(anchor, issued)
        e = vectors(error)
        motion = vectors(backwards(truth, anchor))
        phase_data.append(torch.cat(((local_rms(odd_short) / scale).log1p(), (local_rms(e) / scale).log1p(),
                                     estimate(e, odd_short), estimate(e, even_short), cosine(odd_short, motion),
                                     cosine(odd_short, last_motion)), dim=-1))
    support = torch.cat(phase_data, dim=3)
    reindex = gather_order(x)[:, None, None, :, None].expand_as(support)
    time_wrong = support.gather(3, reindex)
    # Preserve the per-window support values and their marginal energies, using a legal deterministic offset.
    offsets = reindex[:, 0, 0, 0, 0]
    position_wrong = torch.where((offsets == 1)[:, None, None, None, None], support.roll(1, dims=1),
                                 torch.where((offsets == 2)[:, None, None, None, None], support.roll(1, dims=2),
                                             support.roll((1, 1), dims=(1, 2))))

    def context(chosen):
        return torch.cat((observed.flatten(3), chosen.flatten(3)), dim=-1).permute(0, 3, 1, 2).contiguous()

    local = current(raw).permute(0, 4, 3, 1, 2).contiguous()
    legal_history = current(proxy).permute(0, 4, 3, 1, 2).contiguous()
    base = context(support)
    folded = {"phase": (base, local), "position_control": (context(position_wrong), local),
              "time_control": (context(time_wrong), local), "history_query": (base, legal_history),
              "even_control": (base, local)}
    return folded, direction, even


class PhaseReadout(nn.Module):
    def __init__(self, context_channels=110, query_channels=13):
        super().__init__()
        self.context = nn.Conv2d(context_channels, WIDTH, 1)
        self.query = nn.Conv3d(query_channels, WIDTH, (5, 1, 1), padding=(2, 0, 0))
        self.temporal = nn.Conv3d(WIDTH, WIDTH, (5, 1, 1), padding=(2, 0, 0))
        self.spatial = nn.Conv3d(WIDTH, WIDTH, (1, 3, 3), padding=(0, 1, 1))
        self.output = nn.Conv3d(WIDTH, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, evidence, query):
        local = self.query(query)
        learned = F.silu(local + self.context(evidence).unsqueeze(2))
        state = learned + F.silu(self.temporal(learned))
        state = state + F.silu(self.spatial(state))
        return self.output(state).tanh().permute(0, 3, 4, 2, 1), state


def delta(odd, even, coefficient, arm):
    if arm == "even_control":
        return field(coefficient * even)
    return field(shift(odd, even, coefficient))
