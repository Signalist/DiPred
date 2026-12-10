"""Train a lawful coverage feature and its matched lead-readout controls."""

import argparse
import json
from pathlib import Path

import torch

from coverage_splits import DESIGNS, HERE, designs
from fit_leads import data, run_one
from kinematics_data import device, digest
from observation_profile import PROFILES, normalize, observed_ctx, profile, standardize, train_bank
from readout_data import FIT, VALID, frozen_state


def subset(loaded, ix):
    pack, meta, ids = loaded
    return {k: v[ix] for k, v in pack.items()}, meta.iloc[ix].reset_index(drop=True), ids


def use_context(loaded, features, history=False):
    tensors, rows, ids = loaded
    tensors = dict(tensors)
    if history:
        tensors["full"], tensors["local"] = tensors["pure"], tensors["only"]
    tensors["full"] = observed_ctx(tensors["full"], features)
    return tensors, rows, ids


def references(train):
    a, tm, _ = train
    with torch.no_grad():
        banks, crossfit = train_bank(a["full"], tm)
        return banks, crossfit, normalize(a["full"][..., 14:18])


def run(root, seeds, steps, requested, modes, folds):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    train_all, val_all = data(FIT, frozen), data(VALID, frozen)
    cuts = designs(train_all[1], val_all[1])
    for (fold, design), (tx, vx, note) in cuts.items():
        if design not in requested or fold not in folds:
            continue
        train, val = subset(train_all, tx), subset(val_all, vx)
        banks, crossfit, active_stats = references(train)
        directory = root / f"gap{fold}_{design}"
        directory.mkdir(exist_ok=True, parents=True)
        banks_path = directory / "observed_banks.pt"
        torch.save(dict(banks=banks, activity=active_stats, coverage=normalize(crossfit)), banks_path)
        note.update(split_code=digest(HERE / "coverage_splits.py"),
                    profile_code=digest(HERE / "observation_profile.py"),
                    banks=digest(banks_path), train=train[2], validation=val[2])
        (directory / "selection.json").write_text(json.dumps(note, indent=2) + "\n")
        for seed in seeds:
            for mode in modes:
                if design == "near" and mode != "zero":
                    continue
                tf, vf = train[0]["full"], val[0]["full"]
                if mode in ("coverage", "displaced", "history"):
                    reference = dict(banks=banks, normalization=normalize(crossfit))
                    profile_mode = "coverage" if mode == "history" else mode
                    local_train = crossfit.roll((1, 2), dims=(1, 2)) if mode == "displaced" else crossfit
                    x = standardize(local_train, reference["normalization"])
                    y = profile(vf, profile_mode, reference)
                else:
                    reference = dict(normalization=active_stats)
                    x, y = profile(tf, mode, reference), profile(vf, mode, reference)
                dest = directory / f"{mode}_{seed}"
                run_one(dest, "all", seed, steps, use_context(train, x, mode == "history"),
                        use_context(val, y, mode == "history"), ("prefix",))
                (dest / "profile.json").write_text(json.dumps(dict(
                    feature=mode, selection=digest(directory / "selection.json"),
                    fitter=digest(Path(__file__)), profile_code=digest(HERE / "observation_profile.py"),
                    weights=digest(dest / "prefix.pt"), bands_identical_for_all_profiles=True,
                ), indent=2) + "\n")
                print("finished", fold, design, mode, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--designs", choices=DESIGNS, nargs="+", default=DESIGNS)
    p.add_argument("--profiles", choices=PROFILES + ("history", "displaced"), nargs="+", default=PROFILES)
    p.add_argument("--folds", choices=range(4), type=int, nargs="+", default=list(range(4)))
    args = p.parse_args()
    run(args.output, args.seeds, args.steps, args.designs, args.profiles, args.folds)
