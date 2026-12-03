"""Test a patch state with separate residual level and signed frame increments."""
import argparse

import torch

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import STATE
from .patch_coefficient_state import RANK
from .train_signed_field import R, load, partitions, plan, train
from .unbounded_patch_state import UnboundedPatchState, UnboundedTransition

TAG = "patch_rate_state"
ARMS = ("rate_spatial", "rate_point", "latent_spatial")


class RateTransition(UnboundedTransition):
    def forward(self, current, previous, mode):
        prediction, neighborhood = mode.split("_")
        peer = current if neighborhood == "point" else None
        keep_level, keep_rate, *reset = self.apply_transition(
            self.gates, current, previous, peer
        ).sigmoid().split(RANK, dim=1)
        reset = torch.cat(reset, dim=1)
        if peer is not None:
            peer_reset = self.gates(torch.cat((current, current), dim=1)).sigmoid()[:, STATE:]
            peer = peer_reset * current
        level_proposal, rate_proposal = self.apply_transition(
            self.proposal, current, reset * previous, peer
        ).split(RANK, dim=1)
        level, rate = previous.split(RANK, dim=1)
        rate = keep_rate * rate + (1. - keep_rate) * rate_proposal.tanh()
        if prediction == "rate":
            level = level + rate
        level = keep_level * level + (1. - keep_level) * level_proposal
        return torch.cat((level, rate), dim=1)


class PatchRateState(UnboundedPatchState):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("free_spatial")
        self.arm = arm
        original = self.cell
        with torch.random.fork_rng(devices=[]):
            self.cell = RateTransition()
        self.cell.load_state_dict(original.state_dict())
        # All arms start with exactly zero correction and train the same rate channels.
        with torch.no_grad():
            self.cell.proposal.weight.zero_()
            self.cell.proposal.bias.zero_()

    def coefficient_sequence(self, drivers, mode, perturbation=None):
        level, rate = drivers[:, 0].split(RANK, dim=1)
        state = torch.cat((level, torch.zeros_like(rate)), dim=1)
        if perturbation is not None:
            state = state + perturbation
        frames = [state[:, :RANK]]
        for current in drivers[:, 1:].unbind(dim=1):
            state = self.cell(current, state, mode)
            frames.append(state[:, :RANK])
        return torch.stack(frames, dim=1)


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def load_rate(arm, seed):
    return load(arm, seed, PatchRateState, paths)


@torch.no_grad()
def audit():
    models = {}
    for arm in ARMS:
        torch.manual_seed(42)
        models[arm] = PatchRateState(arm)
    ref = models["rate_spatial"].state_dict()
    for model in models.values():
        assert sum(p.numel() for p in model.parameters()) == 6231
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, ref[name], rtol=0., atol=0.)
    cell = models["rate_spatial"].cell
    x = torch.zeros(1, STATE, 8, 16)
    previous = x.clone()
    previous[:, RANK, 2, 4] = 1.
    cell.gates.weight.zero_()
    cell.gates.bias.zero_()
    estimate = cell(x, previous, "rate_spatial")
    hidden = cell(x, previous, "latent_spatial")
    assert estimate[0, 0, 2, 4] == .25 and not hidden[:, :RANK].count_nonzero()
    cell.proposal.weight.normal_(std=.025)
    affected = {}
    for mode in ("rate_spatial", "rate_point"):
        delta = cell(x, previous, mode) - cell(x, torch.zeros_like(previous), mode)
        delta[:, :, 2, 4] = 0.
        affected[mode] = delta.norm().item()
    assert affected["rate_spatial"] > 0. and affected["rate_point"] == 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    audit()
    if not args.audit_only:
        native = Native()
        fit, held = partitions(Episodes("dipred", "fit"))
        schedule = plan(fit, args.seed)
        for arm in args.arms:
            train(native, fit, held, schedule, arm, args.seed, PatchRateState, paths)
