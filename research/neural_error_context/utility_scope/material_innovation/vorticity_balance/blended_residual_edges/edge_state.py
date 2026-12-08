"""Read the ordered coupling between same-issue diffusion revisions and physical forecast leads."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from audit_directions import support
from audit_remaining_directions import basis_for, remove
from episode_model import UNIT, coarse
from observed_pairs import TARGETS

ARMS = ("joint_latent", "physical_control", "terminal_control", "motion_control")


@dataclass
class EdgeInputs:
    anchor: torch.Tensor
    query: torch.Tensor
    clean: torch.Tensor
    hidden: torch.Tensor
    terminal: torch.Tensor
    strength: torch.Tensor
    support_key: torch.Tensor
    support_error: torch.Tensor
    support_motion: torch.Tensor
    chart: tuple

    def __len__(self):
        return len(self.anchor)


def trailing(value, lag):
    index = (torch.arange(value.shape[2], device=value.device) - lag).clamp_min(0)
    return value[:, :, index]


def lag_fields(value):
    return torch.cat([value, value - trailing(value, 1), value - trailing(value, 4)], dim=1)


def align_norm(value, norm):
    measured = value.norm(dim=1, keepdim=True)
    fallback = torch.full_like(value, 1 / sqrt(value.shape[1]))
    return norm * torch.where(measured > 1e-9, value / measured.clamp_min(1e-9), fallback)


def flatten_tiles(x):
    n, c, t, h, w = x.shape
    return x.permute(0, 3, 4, 1, 2).reshape(n * h * w, c * t)


def restore_tiles(x, reference):
    n, c, t, h, w = reference.shape
    return x.reshape(n, h, w, c, t).permute(0, 3, 4, 1, 2)


def expand(x):
    return x.repeat_interleave(4, -2).repeat_interleave(4, -1)


@torch.no_grad()
def packet(x, b, h, p, blend, rate, stage, auxiliary):
    n = len(x)
    clean, hidden = stage
    assert clean.shape == (n, 4, 2, 20, 8, 16) and hidden.shape == (n, 32, 4, 8, 16)
    observed, center = coarse(x), coarse(blend)
    recent = observed[:, :, -1:]
    h_gap, b_gap = coarse(p - h), coarse(b - blend)
    last = recent.expand_as(center)
    prior = ((recent - observed[:, :, -5:-4]) / 4).expand_as(center)
    history_power = observed.diff(dim=2).square().mean(dim=2, keepdim=True).sqrt().expand_as(center)
    query_base = torch.cat((lag_fields(center), h_gap, b_gap, last, prior, history_power), dim=1)
    t = torch.arange(1, 21, dtype=rate.dtype, device=x.device)[None, None, :, None, None]
    clock = rate.view(n, 1, 1, 1, 1)
    query = torch.cat(((query_base / UNIT).asinh(), (t * clock / 40).expand_as(center[:, :1]),
                       (clock / 2).expand_as(center[:, :1])), dim=1)

    revision = clean.diff(dim=1)
    assert revision.shape[2:] == center.shape[1:]
    latent = hidden.diff(dim=2)
    strength = latent.norm(dim=1, keepdim=True)
    terminal = align_norm(hidden[:, :, -1:].expand_as(latent), strength)
    torch.testing.assert_close(terminal.norm(dim=1, keepdim=True), strength, rtol=5e-6, atol=2e-8)

    signed, motion = support(x, rate, auxiliary)
    power = signed.norm(dim=1, keepdim=True)
    motion = align_norm(motion, power)
    actual = observed[:, :, list(TARGETS)]
    change = actual - observed[:, :, [i - 1 for i in TARGETS]]
    elapsed = (x.new_tensor(TARGETS) - 19)[None, None, :, None, None] * clock / 20
    key = torch.cat(((torch.cat((actual, change, power), dim=1) / UNIT).asinh(),
                     elapsed.expand_as(actual[:, :1])), dim=1)

    fields = (h_gap, b_gap, center, center-last)
    basis = basis_for([flatten_tiles(value.double()) for value in fields])
    chart = tuple(v.reshape(n, 8, 16, 40).float() for v in basis)
    return EdgeInputs(blend, query, revision, latent, terminal, strength, key,
                      (signed / UNIT).asinh(), (motion / UNIT).asinh(), chart)


def physical_control(clean, strength):
    nearby = (torch.arange(20, device=clean.device)[:, None]
              + torch.arange(-7, 9, device=clean.device)[None]).clamp(0, 19)
    field = clean[:, :, :, nearby].permute(0, 2, 4, 1, 3, 5, 6).flatten(1, 2)
    return align_norm(field, strength.unsqueeze(3))


class EdgeState(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(18, 16, 3, padding=1), nn.SiLU(),
                                   nn.Conv3d(16, 16, (3, 1, 1), dilation=(2, 1, 1), padding=(2, 0, 0)),
                                   nn.SiLU())
        self.stage = nn.Sequential(nn.Conv3d(40, 16, 1), nn.SiLU(), nn.Conv3d(16, 16, 1))
        self.elapsed_lookup = nn.Conv3d(16, 8, 1)
        self.support_key = nn.Conv3d(6, 8, (1, 3, 3), padding=(0, 1, 1))
        self.support_value = nn.Sequential(nn.Conv3d(8, 8, 1), nn.SiLU())
        self.decode = nn.Sequential(nn.Conv3d(32, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, data, ids, arm):
        q = self.query(data.query[ids])
        seek = self.elapsed_lookup(q)
        clean, strength = data.clean[ids], data.strength[ids]
        n, stages, _, t, h, w = clean.shape
        signal = data.terminal[ids] if arm == "terminal_control" else data.hidden[ids]
        features = (physical_control(clean, strength) if arm == "physical_control" else
                    signal.unsqueeze(3).expand(n, 32, stages, t, h, w))
        edge = lag_fields(clean.reshape(n * stages, 2, t, h, w))
        edge = edge.reshape(n, stages, 6, t, h, w).transpose(1, 2)
        energy = strength.unsqueeze(3).expand(n, 1, stages, t, h, w).asinh()
        clock = clean.new_tensor((-1, 0, 1)).view(1, 1, stages, 1, 1, 1).expand_as(energy)
        encoded = torch.cat((features.asinh(), (edge / UNIT).asinh(), energy, clock), dim=1)
        encoded = encoded.transpose(1, 2).reshape(n * stages, 40, t, h, w)
        k, v = self.stage(encoded).reshape(n, stages, 16, t, h, w).chunk(2, dim=2)
        attention = (k * seek[:, None]).sum(2).div(sqrt(8)).softmax(1).unsqueeze(2)
        stage_state = (attention * v).sum(1)

        contact = data.support_key[ids]
        observed = data.support_motion if arm == "motion_control" else data.support_error
        support_k = self.support_key(contact)
        support_v = self.support_value(torch.cat((contact, observed[ids]), dim=1))
        scores = torch.einsum("ncthw,ncshw->ntshw", seek, support_k) / sqrt(8)
        observed_state = torch.einsum("ntshw,ncshw->ncthw", scores.softmax(2), support_v)
        raw = self.decode(torch.cat((q, stage_state, observed_state), dim=1))
        chart = [axis[ids].reshape(n * h * w, 40) for axis in data.chart]
        allowed = restore_tiles(remove(flatten_tiles(raw), chart), raw)
        action = UNIT * expand(allowed)
        return data.anchor[ids] + action, action, stage_state, observed_state


@torch.inference_mode()
def predict(model, data, arm):
    values = [model(data, ix, arm)[:2] for ix in torch.arange(len(data), device=data.anchor.device).split(8)]
    return tuple(torch.cat(pieces) for pieces in zip(*values))
