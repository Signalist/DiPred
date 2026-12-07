"""Generate honest source expert predictions at a common training budget."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
import extend_mixed_budget as budget
from fit_expanded_anchor import grouped_split
from fit_larger_sources import OUT as LARGE
from fit_mixed_native import KEYS, packed, select
import fit_operator
from fit_operator import predict, restore
from fit_temporal_coverage import OUT as TIMES, old_bundles
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experts"
NAMES = ("expanded_signed", "middle_signed", "mixed_signed")
SEEDS = (42, 7, 109)


def pools(block, ends, times, fold):
    records = (ends[ends.fold.eq(fold) & ends.pool.eq("expanded")],) + tuple(
        times[times.fold.eq(fold) & times.scope.eq(t)] for t in ("middle", "mixed"))
    parts = [select(block, frame[KEYS].reset_index(drop=True)) for frame in records]
    assert all(set(part["rows"].file) == set(parts[-1]["rows"].file) for part in parts)
    return parts


def known_model(fold, arm, source, seed, out, binding):
    parent = budget.ROOT / f"budget_seed{seed}"
    key = f"{fold}/{arm}"
    if arm != "middle_signed":
        original = parent / key
        assert sha_file(original / "receipt.json") == read_json(parent / "receipt.json")["fits"][key]
        return restore(original, budget.UPDATES), sha_file(original / "receipt.json")
    earlier = TIMES / str(seed)
    original = earlier / key
    assert sha_file(original / "receipt.json") == read_json(earlier / "receipt.json")["fits"][key]
    draws = budget.ordered_draws(source["rows"], seed + fold)
    assert draws[:480] == read_json(original / "order.json")
    model = budget.fit(source, draws, original, arm, out / key, binding)[0]
    return model, sha_file(out / key / "receipt.json")


def group_policy(source, fold, held):
    partition = grouped_split(source["rows"])
    assert set(partition).isdisjoint(held)
    counts = source["rows"].group.map(partition).value_counts()
    assert len(counts) == 3 and counts.min() > 0
    return pd.DataFrame(dict(fold=fold, group=list(partition), inner=list(partition.values())))


def oof_points(parts, partition, seed, fold, dest, stamp):
    mixed = parts[-1]
    held = mixed["rows"].group.map(partition.set_index("group").inner).to_numpy()
    result = [torch.empty_like(mixed["c"], device="cpu") for _ in parts]
    fits = {}
    for inner in sorted(set(held.tolist())):
        test = np.flatnonzero(held == inner).tolist()
        test_groups = set(mixed["rows"].iloc[test].group)
        for m, (name, original) in enumerate(zip(NAMES, parts)):
            fit_rows = original["rows"][~original["rows"].group.isin(test_groups)].reset_index(drop=True)
            exposed = set(fit_rows.group)
            assert exposed.isdisjoint(test_groups) and set(original["rows"].group) == exposed | test_groups
            source = select(original, fit_rows)
            draws = budget.ordered_draws(source["rows"], seed + fold)
            key = f"inner/{fold}/{inner}/{name}"
            location = dest / key
            fit_operator.train_model(source, "solve_aligned", seed, draws, location, stamp, False)
            fits[key] = sha_file(location / "receipt.json")
            model = restore(location, budget.UPDATES)
            result[m][test] = predict(model, mixed, test, "solve_aligned")
            print(seed, fold, inner, name, "source-held expert complete", flush=True)
    points = torch.stack(result, dim=1)
    assert points.isfinite().all()
    return points, fits


def run(seed):
    budget.SEED = seed
    fit_operator.STEPS = (480, budget.UPDATES)
    panels, encoded, data = load_panels()
    previous, old = old_bundles()
    block = packed((*encoded, previous))
    assert not block["rows"].duplicated(KEYS).any()
    ends = LARGE / str(seed)
    times = TIMES / str(seed)
    src_end = checked(ends, "source_counts.csv")
    src_times = checked(times, "temporal_source.csv")
    prior = budget.ROOT / f"budget_seed{seed}"
    dest = OUT / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    definition = dest / "definition.json"
    settings = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "EXPERT_PROTOCOL.md"),
                    training_code=sha_file(budget.__file__), inner_trainer=sha_file(fit_operator.__file__),
                    panel=data, old_data=old, temporal=sha_file(times / "receipt.json"),
                    end=sha_file(ends / "receipt.json"), previous_960=sha_file(prior / "receipt.json"),
                    steps=list(fit_operator.STEPS), seed=seed, members=list(NAMES), groups_per_outer=3)
    if definition.exists():
        assert read_json(definition) == settings
    else:
        write(definition, settings)
    stamp = sha_file(definition)
    archive = CACHE / f"dipred-coverage-experts-{stamp[:20]}.pt"
    finished = dest / "receipt.json"
    if finished.exists() and archive.exists():
        receipt = read_json(finished)
        assert receipt["definition"] == stamp and receipt["forecast_sha256"] == sha_file(archive)
        return
    fits, external, groups, payload = {}, {}, [], []
    for fold, held in enumerate(FOLDS):
        origins = pools(block, src_end, src_times, fold)
        source = origins[-1]
        partition = group_policy(source, fold, held)
        src_points, receipts = oof_points(origins, partition, seed, fold, dest, stamp)
        fits.update(receipts)
        groups.append(partition)
        members = []
        for name, src in zip(NAMES, origins):
            model, mark = known_model(fold, name, src, seed, dest / "outer", stamp)
            external[f"{fold}/{name}"] = mark
            members.append(model)
        target = {}
        for scope, panel, features in zip(PANEL_NAMES, panels, encoded):
            _, idx = fold_arrays(panel["rows"].to_dict("records"), held)
            keys = panel["rows"].iloc[idx][KEYS]
            assert set(keys.group) <= set(held) and set(keys.file).isdisjoint(source["rows"].file)
            values = torch.stack([predict(model, features, idx, "solve_aligned") for model in members], dim=1)
            assert values.shape[1:] == (3, 2, 20, 32, 64) and values.isfinite().all()
            target[scope] = dict(keys=keys.to_dict("records"), points=values)
        payload.append(dict(fold=fold, sources=source["rows"][KEYS].to_dict("records"),
                            inner=source["rows"].group.map(partition.set_index("group").inner).tolist(),
                            train_points=src_points, outer=target))
    assert len(fits) == 27
    split = dest / "inner_groups.csv"
    pd.concat(groups, ignore_index=True).to_csv(split, index=False)
    save(dict(definition=stamp, experts=list(NAMES), folds=payload), archive)
    write(finished, dict(definition=stamp, inner_models=fits, outer_models=external,
          forecast_cache=archive.name, forecast_sha256=sha_file(archive), stored_true_targets=False,
          updates=(len(fits) + len(FOLDS)) * budget.UPDATES, new_native_denoises=0, new_confirmation_opened=0,
          products={split.name: sha_file(split)}))
    print(seed, archive.name, "expert vectors cached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    run(parser.parse_args().seed)
