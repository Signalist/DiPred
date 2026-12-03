"""Train spatial, pointwise, and framewise patch heads with matched late release loss."""
import argparse
import json

import torch

from flow import Native
from .data import Episodes, ROOT
from .native_feedback_loss import SuccessorLoss, WEIGHT
from .train_signed_field import R, load, partitions, plan, train
from .unbounded_patch_point import ARM as POINT, UnboundedPointControl, audit_point
from .unbounded_patch_state import UnboundedPatchState

TAG = "late_release_patch_state"
ARMS = ("spatial_released", "point_released", "instant_released")


def build(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "point_released":
        return UnboundedPointControl(POINT)
    return UnboundedPatchState("free_" + arm.split("_")[0])


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def load_released(arm, seed):
    return load(arm, seed, build, paths)


class PatchReleaseLoss(SuccessorLoss):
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


def audit():
    audit_point()
    initial = None
    for arm in ARMS:
        torch.manual_seed(42)
        model = build(arm)
        assert sum(p.numel() for p in model.parameters()) == 6231
        if initial is None:
            initial = model.state_dict()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[name], rtol=0., atol=0.)
    loss = PatchReleaseLoss(ARMS[0])
    error = torch.tensor([.5, 2.])
    primary = error.square().mean()
    for late in (False, True):
        loss.window = (torch.zeros(1, requires_grad=late), torch.zeros(1))
        torch.testing.assert_close(loss(error), primary * (1 + WEIGHT * late))
    assert loss.supervised == 2 and loss.successors == 1


def fit(seed, arms):
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    schedule = plan(source, seed)
    expected = dict(supervised=sum(depth for _, _, depth in schedule),
                    successors=sum(depth-1 for _, _, depth in schedule),
                    sample_denoiser_calls=sum(len(rows)*(burn+depth)*4 for rows, burn, depth in schedule))
    for arm in arms:
        criterion = PatchReleaseLoss(arm)
        resuming = paths(arm, seed)[1].exists()
        train(native, source, held, schedule, arm, seed, criterion.factory, paths, criterion)
        if not resuming:
            assert (criterion.supervised, criterion.successors) == (expected["supervised"], expected["successors"])
        print(arm, "supervised", criterion.supervised, "weighted", criterion.successors, flush=True)
    (R / f"{TAG}_{seed}_schedule.json").write_text(json.dumps(dict(**expected, auxiliary_weight=WEIGHT), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    audit()
    if not args.audit_only:
        fit(args.seed, args.arms)
