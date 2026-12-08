"""Prepare launch-time momentum flux features and learn a physical velocity readout."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from edge_state import align_norm, expand
from episode_model import UNIT, coarse
from support_age import AGES, estimate, physical_history, positions

ARMS = ("observed_flux", "time_mismatch", "resolved_direction", "history_query", "backtest_motion")
VELOCITY_SCALE = UNIT
STRESS_SCALE = UNIT**2
AGES_04 = (*AGES[1]["earlier"], *AGES[1]["recent"])
WIDTH = 12


def moment(u):
    a, b = u[:, :1], u[:, 1:2]
    return torch.cat(((a.square()+b.square())/2, (a.square()-b.square())/2, a*b), dim=1)


def stress(u):
    fluctuation = u - expand(coarse(u))
    return coarse(moment(fluctuation))


def matched(value, true):
    level = true.norm(dim=1, keepdim=True)
    estimate = align_norm(value, level)
    torch.testing.assert_close(estimate.norm(dim=1, keepdim=True), level, rtol=3e-6, atol=2e-8)
    return estimate


@dataclass
class FluxData:
    anchor: torch.Tensor
    query: torch.Tensor
    native: torch.Tensor
    history_direction: torch.Tensor
    key: torch.Tensor
    observed: dict
    resolved: dict

    def __len__(self):
        return len(self.anchor)


@torch.no_grad()
def prepare(edges, x, native, history, rate, short, *, audit=False):
    visible = physical_history(x, rate)
    subsampled = coarse(visible)
    _, targets = positions(x.device, AGES_04, 1)
    auxiliary, actual, _, previous = estimate(short, subsampled, AGES_04, 1)
    full = visible[:, :, targets]
    tau = stress(full)
    r = moment(actual) - moment(auxiliary)
    native_tau = stress(native)
    archive_tau = stress(history)
    center_tau = stress(edges.anchor)
    if audit:
        # The comparisons use identical batch sizes for all masked auxiliary calls.
        low = subsampled[:2]
        unchanged = estimate(short, low, AGES_04, 1)[0]
        use, _ = positions(x.device, AGES_04, 1)
        for j, index in enumerate(use):
            changed = low.clone()
            mask = ~torch.isin(torch.arange(low.size(2), device=x.device), index)
            changed[:, :, mask] += .45
            torch.testing.assert_close(estimate(short, changed, AGES_04, 1)[0][:, :, j],
                                       unchanged[:, :, j], rtol=0, atol=0)
        f = full[:2].double()
        low_f = coarse(f)
        torch.testing.assert_close(stress(f), coarse(moment(f))-moment(low_f), atol=1e-13, rtol=1e-9)
        torch.testing.assert_close(stress(f+.6), stress(f), atol=1e-13, rtol=1e-9)
    age = -x.new_tensor(AGES_04)[None, None, :, None, None].expand_as(tau[:, :1]) / 10
    v = (torch.cat((actual, actual-previous, actual-auxiliary), dim=1) / VELOCITY_SCALE).asinh()
    magnitudes = tau[:, 1:].norm(dim=1, keepdim=True), r[:, 1:].norm(dim=1, keepdim=True)
    key = torch.cat((v, age, (torch.cat((tau[:, :1], r[:, :1], *magnitudes), dim=1)/STRESS_SCALE).asinh()), 1)
    query = torch.cat((edges.query, (center_tau/STRESS_SCALE).asinh()), dim=1)
    observed = {
        "actual": tau[:, 1:],
        "swapped": matched(tau[:, 1:].flip(2), tau[:, 1:]),
        "resolved": matched(r[:, 1:], tau[:, 1:]),
    }
    resolved = {
        "actual": r[:, 1:],
        "motion": matched(moment(actual-previous)[:, 1:], r[:, 1:]),
    }
    return FluxData(edges.anchor, query, native_tau, matched(archive_tau[:, 1:], native_tau[:, 1:]),
                    key, observed, resolved)


class FluxHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Conv3d(24, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, WIDTH, 1))
        self.key = nn.Conv3d(11, WIDTH, (1, 3, 3), padding=(0, 1, 1))
        self.value = nn.Sequential(nn.Conv3d(15, 16, (1, 3, 3), padding=(0, 1, 1)),
                                   nn.SiLU(), nn.Conv3d(16, WIDTH, 1))
        self.decoder = nn.Sequential(nn.Conv3d(2 * WIDTH, 16, 3, padding=1), nn.SiLU(), nn.Conv3d(16, 2, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, data, ids, arm):
        direction = data.history_direction if arm == "history_query" else data.native[:, 1:]
        native = torch.cat((data.native[ids, :1], direction[ids]), dim=1)
        heads = self.query(torch.cat((data.query[ids], (native / STRESS_SCALE).asinh()), dim=1))
        name = {"time_mismatch": "swapped", "resolved_direction": "resolved"}.get(arm, "actual")
        residual = data.resolved["motion" if arm == "backtest_motion" else "actual"]
        support = torch.cat((data.observed[name][ids], residual[ids]), dim=1)
        contact = data.key[ids]
        value = self.value(torch.cat((contact, (support / STRESS_SCALE).asinh()), dim=1))
        attention = (torch.einsum("ncthw,ncshw->ntshw", heads, self.key(contact)) / sqrt(WIDTH)).softmax(2)
        state = torch.einsum("ntshw,ncshw->ncthw", attention, value)
        delta = VELOCITY_SCALE * expand(self.decoder(torch.cat((heads, state), dim=1)))
        return data.anchor[ids] + delta, delta, state, attention
