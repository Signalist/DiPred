"""Compare signed increment integration and matched frame-change supervision."""
import argparse
import copy
import json
import math
from pathlib import Path

import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .patch_coefficient_state import RANK
from .single_window_residual import (
    BATCH, FRAMES, STEPS, TAG as STOCK, build as stock, checkpoint, fit, load_one,
    prepare_panels, score, summarize,
)
from .train_signed_field import R
from .unbounded_patch_point import ARM, UnboundedPointControl

TAG = "single_window_increment"
WEIGHT = .25
ARMS = ("lag_simple", "lag_wide_simple", "lag_spatial", "lag_point", "integrated_spatial",
        "integrated_point", "integrated_framewise", "integrated_mse")
PRIMARY = "integrated_spatial"
PAIRS = (
    ("simple", "no_corrector"), ("wide_simple", "no_corrector"),
    ("lag_simple", "simple"), ("lag_wide_simple", "wide_simple"),
    ("lag_wide_simple", "no_corrector"), ("lag_spatial", "lag_wide_simple"),
    ("lag_spatial", "spatial"), ("lag_spatial", "lag_point"),
    (PRIMARY, "no_corrector"), (PRIMARY, "simple"), (PRIMARY, "lag_wide_simple"),
    (PRIMARY, "wide_simple"), (PRIMARY, "lag_spatial"), (PRIMARY, "integrated_mse"),
    (PRIMARY, "integrated_point"), (PRIMARY, "integrated_framewise"),
    (PRIMARY, "integrated_as_point"), (PRIMARY, "integrated_as_framewise"),
    ("integrated_mse", "spatial"),
)


def integrate(increments, center):
    zero = torch.zeros_like(center)
    path = torch.cat((zero, increments.cumsum(dim=1)), dim=1)
    return center + (path - path.mean(dim=1, keepdim=True))


class IntegratedPatch(UnboundedPointControl):
    def __init__(self, mode):
        super().__init__(ARM)
        self.arm = mode

    def coefficient_sequence(self, drivers, mode, perturbation=None):
        rate = super().coefficient_sequence(drivers, mode, perturbation)
        center = drivers[:, :, :RANK].mean(dim=1, keepdim=True)
        return integrate(rate[:, 1:] / math.sqrt(FRAMES-1), center)


def build(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm.startswith("lag_"):
        return stock(arm[len("lag_"):])
    modes = dict(integrated_point="point", integrated_framewise="instant")
    return IntegratedPatch(modes.get(arm, "spatial"))


def loss(error, arm):
    value = error.square().mean()
    if arm != "integrated_mse":
        value = value + WEIGHT * (error[:, :, 4:] - error[:, :, :-4]).square().mean()
    return value


def audit():
    generator = torch.Generator().manual_seed(42)
    target = torch.randn(2, FRAMES, RANK, 8, 16, generator=generator)
    center = target.mean(1, keepdim=True)
    torch.testing.assert_close(integrate(target.diff(dim=1), center), target, atol=2e-6, rtol=0.)
    reference = None
    for arm in ("lag_spatial", "lag_point", PRIMARY, "integrated_point", "integrated_framewise", "integrated_mse"):
        torch.manual_seed(42)
        model = build(arm)
        assert sum(p.numel() for p in model.parameters()) == 6231
        if reference is None:
            reference = model.state_dict()
        for key, weight in model.state_dict().items():
            torch.testing.assert_close(weight, reference[key], atol=0., rtol=0.)


def load_models(seed):
    models = {arm: load_one(arm, seed, tag=TAG, factory=build) for arm in ARMS}
    models.update({arm: load_one(arm, seed) for arm in ("simple", "wide_simple", "spatial")})
    for name, mode in (("integrated_as_point", "point"), ("integrated_as_framewise", "instant")):
        alternative = copy.copy(models[PRIMARY])
        alternative.arm = mode
        models[name] = alternative
    return models


def run(seeds):
    audit()
    initial = R / f"{STOCK}_verification.json"
    baseline = json.loads(initial.read_text())
    native = Native()
    rows, panels, counts = prepare_panels(native)
    starts = {key: [[r["file"], r["start"]] for r in cases] for key, cases in rows.items()}
    assert starts == baseline["starts"] and counts == baseline["frozen_field_calls"]
    assert [STEPS, BATCH, FRAMES] == [baseline["steps"], baseline["batch"], baseline["output_frames"]]
    for seed in seeds:
        for arm in ("simple", "wide_simple", "spatial"):
            assert sha(checkpoint(arm, seed)) == baseline["weights"][str(seed)][arm]
    fit(native, panels["fit"][1], rows["fit"], panels["source_selection"][1], rows["source_selection"],
        seeds, tag=TAG, arms=ARMS, factory=build, objective=loss)
    del panels["fit"]
    scores, replay = score(native, panels, seeds, loader=load_models, replay_arm=PRIMARY)
    output = R / f"{TAG}_windows.csv.gz"
    scores.to_csv(output, index=False)
    report = summarize(scores, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
             stock_protocol=sha(initial), frames=FRAMES, calls_per_forecast=4,
             frozen_field_calls=counts, steps=STEPS, batch=BATCH, lag4_weight=WEIGHT,
             output=sha(output), replay_max_difference=replay,
             weights={str(s): {a: sha(checkpoint(a, s, TAG)) for a in ARMS} for s in seeds}), indent=2) + "\n")
    print(report.query('metric in ["mse","lag4"] and dataset=="development"').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    run(parser.parse_args().seeds)
