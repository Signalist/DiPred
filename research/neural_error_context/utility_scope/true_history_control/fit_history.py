"""Refit same-centre history and native queries at fixed source coverage."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from coverage_splits import DESIGNS, designs
from fit_conditioned import subset
from fit_leads import data as legacy_data, run_one
from history_basis import ARMS, HERE, XOnlyCenter, cached, native_defaults
from kinematics_data import device, digest
from readout_data import FIT, VALID, frozen_state


def paired_data(roles, model):
    entries = [cached(r, model) for r in roles]
    arrays = ("full", "pure", "local", "only", "scale", "risk", "target", "gram")
    pack = {k: torch.cat([entry[k] for entry in entries]).cuda() for k in arrays}
    frame = pd.DataFrame([meta for e in entries for meta in e["meta"]])
    frame["prior"] = pack["risk"].mean(1).cpu().numpy()
    return pack, frame, {k: v["identity"] for k, v in zip(roles, entries)}


def prepare_inputs(data, arm):
    p, f, desc = data
    if arm != "native_query":
        p = dict(p, full=p["pure"], local=p["only"])
    if arm == "legacy_masked":
        p["full"] = torch.nn.functional.pad(p["full"], (0, 4))
    assert p["full"].shape[-1] == 90 and p["local"].shape[-1] == 31
    return p, f, desc


def run(root, seeds, steps, modes, arms, folds):
    device()
    native_defaults()
    center = XOnlyCenter()
    history = paired_data(FIT, center), paired_data(VALID, center)
    legacy = None
    if "legacy_masked" in arms:
        original = frozen_state()
        legacy = legacy_data(FIT, original), legacy_data(VALID, original)
        for old, new in zip(legacy, history):
            assert old[1].drop(columns="prior").equals(new[1].drop(columns="prior"))
    for (fold, mode), (tx, vx, notes) in designs(history[0][1], history[1][1]).items():
        if fold not in folds or mode not in modes:
            continue
        base = root / f"gap{fold}_{mode}"
        base.mkdir(parents=True, exist_ok=True)
        split = base / "selection.json"
        split.write_text(json.dumps(dict(notes, split_code=digest(Path(__file__).resolve().parent.parent
                                                                   / "coverage_conditioning" / "coverage_splits.py")),
                                    indent=2) + "\n")
        for arm in arms:
            a, b = legacy if arm == "legacy_masked" else history
            fit, val = prepare_inputs(subset(a, tx), arm), prepare_inputs(subset(b, vx), arm)
            for seed in seeds:
                d = base / f"{arm}_{seed}"
                run_one(d, "all", seed, steps, fit, val, ("prefix",))
                (d / "pipeline.json").write_text(json.dumps(dict(
                    arm=arm, seed=seed, selection=digest(split), weight=digest(d / "prefix.pt"),
                    fit_script=digest(Path(__file__)), new_native_evaluations=0,
                    issue_uses_backbone=arm != "history_query",
                ), indent=2) + "\n")
                print("finished", fold, mode, arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--designs", nargs="+", choices=DESIGNS, default=DESIGNS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--folds", nargs="+", type=int, choices=range(4), default=list(range(4)))
    args = p.parse_args()
    run(args.output, args.seeds, args.steps, args.designs, args.arms, args.folds)
