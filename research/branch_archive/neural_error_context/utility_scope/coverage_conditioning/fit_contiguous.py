"""Expose the profile head to contiguous source gaps without new labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_splits import CYLINDER, HERE, designs, file_table, source_fold
from fit_conditioned import subset, use_context
from fit_leads import data, run_one
from kinematics_data import device, digest
from observation_profile import distance, fit_bank, normalize, standardize
from readout_data import FIT, VALID, frozen_state


def corresponding_assignment(meta):
    original = source_fold(meta)
    changed = original.copy()
    cylinder = meta.domain.eq(CYLINDER).to_numpy()
    changed[cylinder] = -1
    ordered = file_table(meta).file.to_numpy()
    expected = [meta.loc[cylinder & (original == i), "file"].nunique() for i in range(4)]
    batches = np.split(ordered, np.cumsum(expected)[:-1])
    for fold, names in enumerate(batches):
        changed[cylinder & meta.file.isin(names).to_numpy()] = fold
        assert set(meta.loc[cylinder & (changed == fold), "file"]) == set(names)
    keys = ["role", "domain", "rate", "fold"]
    pd.testing.assert_series_equal(meta.assign(fold=original).groupby(keys).size(),
                                   meta.assign(fold=changed).groupby(keys).size())
    return original, changed


def references(context, assignment, seen=None):
    x = context[..., :19]
    values = x.new_empty((*x.shape[:-1], 4))
    banks = []
    for fold in range(4):
        member = assignment == fold
        bank = fit_bank(x[~member], 1301 + fold) if seen is None else seen[fold]
        values[member] = distance(x[member], bank)
        banks.append(bank)
    return banks, values


def range_rows(fold, name, train, val, fit_values, valid_values, note):
    tf = fit_values[..., 0].mean((1, 2)).cpu().numpy()
    vf = valid_values[..., 0].mean((1, 2)).cpu().numpy()
    rows = []
    subset = val[val.domain.eq(CYLINDER) & val.file.isin(note["query_files"])]
    for (rate, file), part in subset.groupby(["rate", "file"]):
        available = tf[train.domain.eq(CYLINDER) & train.rate.eq(rate)]
        issued = vf[part.index]
        threshold = float(np.quantile(available, .95))
        rows.append(dict(gap=fold, bank_assignment=name, rate=rate, file=file,
                         train_p50=float(np.quantile(available, .50)), train_p95=threshold,
                         query_mean=float(issued.mean()), query_above_train95=float((issued > threshold).mean())))
    return rows


def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    train, val = data(FIT, frozen), data(VALID, frozen)
    rows = []
    folds = {}
    for (fold, design), (tx, vx, note) in designs(train[1], val[1]).items():
        if design != "blocked":
            continue
        a, b = subset(train, tx), subset(val, vx)
        context, vf = a[0]["full"], val[0]["full"]
        hashed, blocks = corresponding_assignment(a[1])
        old = HERE / "screen" / f"gap{fold}_blocked" / "observed_banks.pt"
        saved = torch.load(old, map_location="cuda")
        with torch.no_grad():
            for label, assign, prior in (("hashed", hashed, saved["banks"]), ("contiguous", blocks, None)):
                banks, raw = references(context, assign, prior)
                valid = torch.stack([distance(vf[..., :19], k) for k in banks]).mean(0)
                rows.extend(range_rows(fold, label, a[1], val[1], raw, valid, note))
                if label == "contiguous":
                    folds[fold] = (banks, raw, valid)
        folder = HERE / "contiguous" / f"gap{fold}_blocked"
        folder.mkdir(exist_ok=True, parents=True)
        banks, raw, valid = folds.pop(fold)
        norm = normalize(raw)
        path = folder / "observed_banks.pt"
        torch.save(dict(banks=banks, coverage=norm, activity=saved["activity"]), path)
        note.update(bank_assignment="contiguous", initial_hashed_bank=digest(old), banks=digest(path),
                    split_code=digest(HERE / "coverage_splits.py"), code=digest(Path(__file__)),
                    profile_code=digest(HERE / "observation_profile.py"), train=a[2], validation=b[2])
        selection = folder / "selection.json"
        selection.write_text(json.dumps(note, indent=2) + "\n")
        d = folder / "coverage_42"
        run_one(d, "all", 42, 900, use_context(a, standardize(raw, norm)),
                use_context(b, standardize(valid[vx], norm)), ("prefix",))
        (d / "profile.json").write_text(json.dumps(dict(
            feature="coverage", selection=digest(selection), fitter=digest(Path(__file__)),
            profile_code=digest(HERE / "observation_profile.py"), weights=digest(d / "prefix.pt"),
        ), indent=2) + "\n")
        print("finished contiguous", fold, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "profile_range.csv", index=False)


if __name__ == "__main__":
    run()
