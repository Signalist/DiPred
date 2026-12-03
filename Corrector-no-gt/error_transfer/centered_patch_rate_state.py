"""Predict patch mean coefficients separately from their signed evolution."""
import argparse

import torch

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import STATE
from .patch_coefficient_state import RANK
from .patch_rate_state import PatchRateState
from .train_signed_field import R, load, partitions, plan, train

TAG = "centered_patch_rate_state"
ARMS = ("centered_rate_spatial", "centered_rate_point", "centered_latent_spatial")


class CenteredPatchRateState(PatchRateState):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm[len("centered_"):])

    def coefficient_sequence(self, drivers, mode, perturbation=None):
        evolving = super().coefficient_sequence(drivers, mode, perturbation)
        # Read the mean from the legal current-window drive. Moving the carried
        # state can change the resulting waveform independently of that mean.
        average = drivers[:, :, :RANK].mean(dim=1, keepdim=True)
        return average + (evolving - evolving.mean(dim=1, keepdim=True))


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def load_centered(arm, seed):
    return load(arm, seed, CenteredPatchRateState, paths)


@torch.no_grad()
def audit():
    state = None
    for arm in ARMS:
        torch.manual_seed(42)
        model = CenteredPatchRateState(arm)
        assert sum(p.numel() for p in model.parameters()) == 6231
        if state is None:
            state = model.state_dict()
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, state[name], rtol=0., atol=0.)
        x = torch.randn(1, 20, STATE, 8, 16)
        pulse = torch.zeros_like(x[:, 0])
        pulse[:, RANK, 2, 4] = 1.
        original = model.coefficient_sequence(x, model.arm)
        perturbed = model.coefficient_sequence(x, model.arm, pulse)
        mean = x[:, :, :RANK].mean(1)
        torch.testing.assert_close(original.mean(1), mean)
        torch.testing.assert_close(perturbed.mean(1), mean)
        if "rate_" in model.arm:
            assert (original - perturbed).abs().max() > 0.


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
            train(native, fit, held, schedule, arm, args.seed, CenteredPatchRateState, paths)
