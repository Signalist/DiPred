"""Train corrections against the native successor they cause on the same rollout."""
import argparse
import json

import torch

from flow import Native
from .data import Episodes, ROOT
from .gated_patch_state import WideSimple
from .local_pulse_credit import Trajectory
from .patch_rate_state import PatchRateState
from .signed_field_recurrence import UNIT
from .train_signed_field import R, load, partitions, plan, train

TAG = "native_feedback_loss"
WEIGHT = .5
ARMS = ("rate_native", "rate_released", "wide_native", "wide_released")


def build(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return PatchRateState("rate_spatial") if arm.startswith("rate_") else WideSimple()


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def load_feedback(arm, seed):
    return load(arm, seed, build, paths)


def native_error(raw, released, release_error):
    # The shared trainer supplies the actual release error in units of UNIT.
    # Recover its label without a gradient through the current correction.
    target = (released - UNIT * release_error).detach()
    return (raw - target) / UNIT


class SuccessorLoss:
    def __init__(self, arm):
        self.kind = arm.rsplit("_", 1)[1]
        self.window = None
        self.supervised = 0
        self.successors = 0

    def factory(self, arm):
        model = build(arm)
        issue = model.issue

        def record(native, context, history, t):
            result = issue(native, context, history, t)
            if torch.is_grad_enabled():
                self.window = result[:2]
            return result

        model.issue = record
        return model

    def __call__(self, error):
        raw, residual = self.window
        self.window = None
        primary = error.square().mean()
        self.supervised += 1
        if not raw.requires_grad:
            return primary
        self.successors += 1
        extra = native_error(raw, raw + residual, error).square().mean() if self.kind == "native" else primary
        return primary + WEIGHT * extra


def audit(native, sample):
    # Use the actual frozen forward on the second release and check gradient ownership.
    model = build("rate_native").cuda()
    prefix = sample[:, :, :20].contiguous()
    with Trajectory(native) as trace:
        first, _ = trace.issue(model, None, prefix, 0)
        second, raw = trace.issue(model, None, first, 20)
        target = sample[:, :, 40:60]
        error = (second - target) / UNIT
        recovered = native_error(raw, second, error)
        torch.testing.assert_close(recovered, (raw - target) / UNIT, atol=2e-5, rtol=1e-6)
        earlier, current, increment = torch.autograd.grad(
            recovered.square().mean(), (first, second, model.cell.proposal.weight), allow_unused=True,
        )
    assert trace.calls == 8 and current is None and earlier.norm() > 0 and increment[-4:].norm() > 0
    assert all(p.grad is None and not p.requires_grad for p in native.net.net.parameters())
    return dict(calls=trace.calls, earlier_release_gradient=earlier.norm().item(),
                increment_gradient=increment[-4:].norm().item(),
                current_release_gradient=None, weight=WEIGHT)


def fit(seed, arms, audit_only):
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    schedule = plan(source, seed)
    expected_windows = sum(depth for _, _, depth in schedule)
    expected_successors = sum(depth - 1 for _, _, depth in schedule)
    sample = source.load(schedule[0][0][:1], 40)
    measured = audit(native, sample)
    (R / f"{TAG}_{seed}_gradient.json").write_text(json.dumps(measured, indent=2) + "\n")
    print("gradient", measured, flush=True)
    if audit_only:
        return
    for arm in arms:
        criterion = SuccessorLoss(arm)
        resuming = paths(arm, seed)[1].exists()
        train(native, source, held, schedule, arm, seed, criterion.factory, paths, criterion)
        if not resuming:
            assert (criterion.supervised, criterion.successors) == (expected_windows, expected_successors)
        print(arm, "supervised", criterion.supervised, "successors", criterion.successors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    fit(args.seed, args.arms, args.audit_only)
