"""Match the slot-replacement procedure using only eligible numerical donors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_blend import draws
from fit_dynamic import setup
from fit_mixed_piv import ARCHITECTURES, CONTROLLED, HERE, OUT as MIXED, STEPS, base_meta, records, subset
from fit_phase import GZIP, save, trusted
from fit_split_state import fit, prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge
from register_state_source import OUT as REGISTERED
from split_state_data import assemble

OUT = HERE / "resample"


def roster(rows):
    trusted(REGISTERED, "registered.csv.gz")
    keys = ["domain", "file", "origin", "rate"]
    registered = pd.read_csv(REGISTERED / "registered.csv.gz", usecols=[*keys, "group", "fold"])
    controlled = rows[rows.domain.eq(CONTROLLED)]
    read = controlled.reset_index().merge(registered, on=keys, validate="one_to_one", suffixes=("", "_registered"))
    assert len(read) == len(controlled) and read.fold.eq(read.fold_registered).all()
    donors = rows.copy()
    donors.loc[read["index"], "group"] = read.group.to_numpy()
    assert donors[donors.domain.eq(CONTROLLED)].group.notna().all()
    return donors


def numeric_donors(rows, eligible, original, seed):
    rng = np.random.default_rng(seed+548)
    clocks = rows.rate.iloc[original[:, :2].ravel()].to_numpy().reshape(-1, 2)
    maps = {
        int(rate): {
            int(group): {name: part.index.to_numpy() for name, part in members.groupby("file")}
            for group, members in cases.groupby("group")
        }
        for rate, cases in rows.iloc[eligible].groupby("rate")
    }
    assert set(maps) == {1, 2}
    picked = np.empty_like(clocks)
    for step, rates in enumerate(clocks):
        previous = None
        for slot, rate in enumerate(rates):
            bank = maps[rate]
            group = rng.choice(list(bank))
            files = sorted(set(bank[group])-{previous})
            if not files:
                available = [g for g in bank if set(bank[g])-{previous}]
                group = rng.choice(available)
                files = sorted(set(bank[group])-{previous})
            previous = rng.choice(files)
            picked[step, slot] = rng.choice(bank[group][previous])
    return picked


def run(rows, raw, stamp, eligible_donors, tag):
    seed = 42
    p, y, weights, _, eligible, views, parents = prepare(rows, raw, stamp, tag)
    allowed = eligible[rows.domain.iloc[eligible].eq(CONTROLLED).to_numpy()]
    original = np.concatenate([draws(rows, eligible, s) for s in (seed, seed+159, seed+160)])
    picked = numeric_donors(eligible_donors, allowed, original, seed)
    old = MIXED / str(seed) / str(tag)
    trusted(old, "substitutions.csv.gz")
    prior = pd.read_csv(old / "substitutions.csv.gz")
    assert np.array_equal(original[:, :2], prior[["numeric_i", "numeric_j"]].to_numpy())
    assert np.array_equal(rows.rate.iloc[picked.ravel()].to_numpy().reshape(-1, 2), prior[["rate_i", "rate_j"]].to_numpy())
    schedule = original.copy()
    schedule[:, :2] = picked
    assert not rows.fold.iloc[schedule.ravel()].eq(tag).any()
    path = OUT / str(tag)
    path.mkdir(exist_ok=True, parents=True)
    prior.assign(numeric_donor_i=picked[:, 0], numeric_donor_j=picked[:, 1]).to_csv(
        path / "substitutions.csv.gz", index=False, compression=GZIP)
    definition = path / "definition.json"
    info = dict(source=stamp, code=digest(Path(__file__)), protocol=digest(HERE / "RESAMPLE.md"),
                same_mixed_draws=digest(old / "receipt.json"), fit_scope=tag, parents=parents,
                draws=digest(path / "substitutions.csv.gz"),
                eligible_controlled_originals=int(rows.file.iloc[allowed].nunique()),
                eligible_controlled_groups=int(eligible_donors.group.iloc[allowed].nunique()))
    if definition.exists():
        old_definition = json.loads(definition.read_text())
        assert all(old_definition[k] == v for k, v in info.items() if k != "code")
    else:
        write(definition, info)
    for arm in ARCHITECTURES:
        fit(p, y, weights, schedule, path / "resample" / arm, arm, seed, digest(definition), checkpoints=STEPS)
        print(tag, arm, "resampling fit", flush=True)
    for scope, r, x, anchor, ids, _ in views:
        if scope == "source_balanced":
            continue
        s = stamp if scope.startswith("source") else data(scope)[2]
        q, _ = assemble(r, x, anchor, ids, s, tag, scope)
        records(r.iloc[ids], q, x["y"][ids], seed, tag, path, scope, ("resample",))
    if tag != "deployment":
        r, q, truth, _, _ = loaded_bridge(tag)
        panel = "measured_expanded" if tag == 3 else "measured_original"
        j = np.flatnonzero(r.panel.eq(panel) & r.group.isin(SPLITS[tag]))
        records(base_meta(r.iloc[j]), subset(q, j), truth[j], seed, tag, path, panel, ("resample",))
    save(path, scope=tag, seed=seed, updates=len(schedule)*len(ARCHITECTURES), new_native_denoises=0,
         new_measured_supervision=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=range(4), type=int, default=list(range(4)))
    parser.add_argument("--deploy", action="store_true")
    a = parser.parse_args()
    setup()
    r, x, s = data("source")
    grouped = roster(r)
    for fold in ("deployment",) if a.deploy else a.folds:
        run(r, x, s, grouped, fold)
