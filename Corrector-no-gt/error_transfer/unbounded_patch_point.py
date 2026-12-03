"""Parameter-matched pointwise state control for the unbounded coefficient model."""
import argparse

import torch

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import STATE
from .patch_coefficient_state import RANK
from .train_signed_field import R, load as load_model, partitions, plan, train
from .unbounded_patch_state import UnboundedPatchState, UnboundedTransition, paths as previous_paths

TAG = "unbounded_patch_point"
ARM = "free_point"


class UnboundedPointTransition(UnboundedTransition):
    def forward(self, current, previous, mode):
        if mode != "point":
            return super().forward(current, previous, mode)
        keep, reset = self.apply_transition(self.gates, current, previous, current).sigmoid().chunk(2, 1)
        current_reset = self.gates(torch.cat((current, current), 1)).sigmoid()[:, STATE:]
        proposed = self.apply_transition(self.proposal, current, reset * previous, current_reset * current)
        signed, latent = proposed.split((RANK, STATE - RANK), dim=1)
        if self.bound:
            signed = signed.tanh()
        candidate = torch.cat((signed, latent.tanh()), dim=1)
        return keep * previous + (1. - keep) * candidate


class UnboundedPointControl(UnboundedPatchState):
    def __init__(self, arm):
        if arm != ARM:
            raise ValueError(arm)
        super().__init__("free_spatial")
        self.arm = "point"
        initial_cell = self.cell
        with torch.random.fork_rng(devices=[]):
            self.cell = UnboundedPointTransition()
        self.cell.load_state_dict(initial_cell.state_dict())


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def load_point(seed):
    return load_model(ARM, seed, UnboundedPointControl, paths)


def load_spatial(seed):
    return load_model("free_spatial", seed, UnboundedPatchState, previous_paths)


def arm_with_pointwise_state(model):
    control = UnboundedPointControl(ARM).to(model.basis.device)
    control.load_state_dict(model.state_dict())
    return control.eval()


def audit_point():
    from .gated_patch_state import GatedTransition

    torch.manual_seed(42)
    spatial = UnboundedPatchState("free_spatial")
    torch.manual_seed(42)
    point = UnboundedPointControl(ARM)
    for key, value in spatial.state_dict().items():
        torch.testing.assert_close(point.state_dict()[key], value, atol=0., rtol=0.)
    with torch.no_grad():
        point.cell.proposal.weight.normal_(std=.035)
        driver = torch.randn(2, STATE, 8, 16)
        previous = torch.randn_like(driver)
        pulse = torch.zeros_like(driver)
        pulse[:, 0, 4, 8] = 1.
        change = point.cell(driver, previous + pulse, "point") - point.cell(driver, previous, "point")
        assert change[:, :, 4, 8].abs().max() > 0
        change[:, :, 4, 8] = 0.
        assert not change.count_nonzero()
        bounded = GatedTransition()
        bounded.load_state_dict(point.cell.state_dict())
        point.cell.bound = True
        torch.testing.assert_close(point.cell(driver, previous, "point"),
                                   bounded(driver, previous, "point"), atol=0., rtol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit_point()
    if not args.audit_only:
        native = Native()
        fit, held = partitions(Episodes("dipred", "fit"))
        train(native, fit, held, plan(fit, args.seed), ARM, args.seed, UnboundedPointControl, paths)
