"""Evaluate late-release patch models with matched trained and same-weight controls."""
import argparse
import copy
import json

import pandas as pd
import torch

from flow import Native, sha
from .late_release_patch_state import ARMS, TAG, load_released
from .local_pulse_credit import Trajectory
from .native_feedback_loss import TAG as FEEDBACK
from .patch_feedback_split import errors
from .score_native_feedback_loss import KEYS, intervals, summarize
from .score_patch_tracking import tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R
from .unbounded_patch_point import TAG as STOCK
from .unbounded_patch_point import arm_with_pointwise_state

PRIMARY = ARMS[0]
BASE = ("wide_released", "wide_simple", "free_spatial", "simple", "no_corrector", "rate_released")
COMPARISONS = tuple((PRIMARY, arm) for arm in (*ARMS[1:], *BASE, "free_point", "free_instant",
                                              "edited_point", "edited_instant")) + (
    ("point_released", "wide_released"), ("instant_released", "wide_released"),
    ("point_released", "free_point"), ("instant_released", "free_instant"),
)


def archive_data(seed, external):
    prefix = FEEDBACK + "_external" if external else FEEDBACK
    path = R / f"{prefix}_{seed}_windows.csv.gz"
    audit = json.loads((R / f"{prefix}_{seed}_audit.json").read_text())
    assert sha(path) == audit["windows"]
    reference = pd.read_csv(path)
    sources = {path.name: audit["windows"]}
    if not external:
        previous = R / f"{STOCK}_{seed}_windows.csv.gz"
        stamped = json.loads((R / f"{STOCK}_verification.json").read_text())["runs"][str(seed)]
        assert sha(previous) == stamped["sha256"]
        old = pd.read_csv(previous).query('dataset!="historical" and arm in ["free_point","free_instant"]')
        reference = pd.concat((reference, old), ignore_index=True)
        sources[previous.name] = stamped["sha256"]
    return reference, audit["train"]["wide_released"], sources


@torch.inference_mode()
def verify_pulse(native, nets, prefix):
    spatial = nets[PRIMARY]
    with Trajectory(native) as trace:
        history, _ = trace.issue(spatial, None, prefix, 0)
        _, raw = trace.issue(spatial, None, history, 20)
    history, raw = ((v - native.mean) / native.std for v in (history, raw))
    _, _, drive = spatial.parts(history, raw)
    impulse = torch.zeros_like(drive[:, 0])
    cy, cx = impulse.shape[-2] // 2, impulse.shape[-1] // 2
    impulse[:, 0, cy, cx] = .05
    result = {}
    for label in (PRIMARY, "edited_point", "edited_instant"):
        net = nets[label]
        before = net.coefficient_sequence(drive, net.arm)
        after = net.coefficient_sequence(drive, net.arm, perturbation=impulse)
        change = after[:, 1:].sub(before[:, 1:])
        local = change[..., cy, cx].norm().item()
        change[..., cy, cx] = 0.
        result[label] = dict(center_norm=local, neighbor_norm=change.norm().item())
    assert trace.calls == 8
    assert result[PRIMARY]["neighbor_norm"] > 0.
    assert result["edited_point"]["center_norm"] > 0. and result["edited_point"]["neighbor_norm"] == 0.
    assert all(value == 0. for value in result["edited_instant"].values())
    return dict(calls=trace.calls, response=result)


def collect(seeds, external):
    native = Native()
    panels = intervals(external)
    tag = TAG + "_external" if external else TAG
    for seed in seeds:
        models, train = {}, {}
        for arm in ARMS:
            models[arm], train[arm] = load_released(arm, seed)
        reference, simple, sources = archive_data(seed, external)
        for name in ("schedule", "calls", "steps", "seed", "batch", "held", "fit_files", "scale", "backbone", "code"):
            assert all(ledger[name] == simple[name] for ledger in train.values()), name
        assert all(ledger["parameters"] == 6231 for ledger in train.values())
        models["edited_point"] = arm_with_pointwise_state(models[PRIMARY])
        models["edited_instant"] = copy.copy(models[PRIMARY])
        models["edited_instant"].arm = "instant"
        _, _, _, ds, cases = panels[0]
        pulse = verify_pulse(native, models, ds.load(cases[:1], 20)[:, :, :20].contiguous())
        tracking = tracking_metrics(models[PRIMARY].basis)

        def metrics(prediction, raw, target):
            return {**tracking(prediction, raw, target), **errors(prediction, raw, target)}

        results = []
        old = reference[reference.arm.isin((*BASE, "free_point", "free_instant"))]
        for role, panel, horizon, ds, cases in panels:
            anchors = old.query('dataset==@role and panel==@panel and arm=="wide_released"').set_index(KEYS).sort_index().index
            for arm, model in models.items():
                episode_batches = [[case] for case in cases] if external else [cases]
                rows = pd.concat([evaluate(native, model, ds, batch, horizon, arm, extra_metrics=metrics)
                                  for batch in episode_batches], ignore_index=True)
                assert rows.set_index(KEYS).sort_index().index.equals(anchors)
                results.append(rows.assign(dataset=role, panel=panel, seed=seed))
            print(seed, role, panel, len(cases), flush=True)
        output = R / f"{tag}_{seed}_windows.csv.gz"
        fresh = pd.concat(results, ignore_index=True)
        pd.concat((old, fresh), ignore_index=True).to_csv(output, index=False)
        (R / f"{tag}_{seed}_audit.json").write_text(json.dumps(
            dict(windows=sha(output), previous=sources, budgets={**train, "wide_released": simple},
                 evaluation_calls=len(fresh)*4, pulse=pulse), indent=2
        ) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    if not args.summary:
        collect(args.seeds, args.external)
    tag = TAG + "_external" if args.external else TAG
    pairs = tuple(c for c in COMPARISONS if c[1] not in ("free_point", "free_instant")) if args.external else COMPARISONS
    summarize(args.seeds, args.external, tag=tag, comparisons=pairs)
