"""Prepare matched source and held law-only packets for the frozen-anchor state fit."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_actual_predictors import input_bundle
from fit_conditioned import metadata
from fit_dictionary import BASIS, EXPERTS, packet
from fit_episode import strategy
from fit_experts import initial, restore
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from frozen_reference import FrozenReference
from hidden_cache import tensor_keys
from physical_fields import KEYS, SCOPES
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from source_geometry import source_rows
from support_state import join, make_state

KEY = KEYS[:-1]


def source_slots(a, b, archive, fold):
    left, right = (panel.data["rows"][KEY].reset_index(drop=True).assign(index=lambda q: q.index)
                   for panel in (a, b))
    pairs = left.merge(right, on=KEY, suffixes=("_piv", "_cfd"), validate="one_to_one")
    pairs = pairs[pairs.boundary.isin((38, 956))].reset_index(drop=True)
    for panel, label in ((a, "piv"), (b, "cfd")):
        hashes = tensor_keys(panel.data["x"][pairs[f"index_{label}"].tolist()])
        pairs[f"{label}_sha256"] = hashes
        pairs[f"{label}_stages"] = [key in archive.index for key in hashes]
    complete = (pairs.piv_stages & pairs.cfd_stages).groupby(pairs.file).transform("all")
    pairs = pairs[complete].reset_index(drop=True)
    assert len(pairs) == (36, 36, 48)[fold] and set(pairs.group).isdisjoint(FOLDS[fold])
    return pairs


def schedule(pairs, seed, steps):
    rng = np.random.default_rng(seed)
    files = []
    for _, f in pairs.groupby("file", sort=True):
        endpoints = [q.sort_values("rate").index.to_numpy()
                     for _, q in f.groupby("boundary", sort=True)]
        assert len(endpoints) == 2 and all(pairs.iloc[v].rate.tolist() == [1, 2] for v in endpoints)
        files.append(endpoints)
    order = np.array([[j for i in rng.choice(len(files), 2, replace=False)
                      for j in files[i][rng.integers(2)]] for _ in range(steps)])
    draws = np.concatenate((order, len(pairs) + order), axis=1)
    assert draws.min() == 0 and draws.max() == 2 * len(pairs) - 1
    assert len(np.unique(draws)) == 2 * len(pairs)
    return draws


@torch.no_grad()
def prepare_fold(bank, archive, fold, config, anchor_receipts, aux, grids):
    a, b, panels, _, _, cutoff, *_ = bank.fold(fold)
    pairs = source_slots(a, b, archive, fold)
    model = FrozenReference(fold, anchor_receipts)
    stem, proxy = strategy("measured", fold, 42, cutoff)
    readers = [load(ref / str(fold) / "pair_mse", 960) for ref in (NATIVE_FITS, HISTORY_FITS)]
    weights = coefficients(fold)
    stats_file = BASIS / f"stats_{fold}.json"
    assert config["basis"]["products"][stats_file.name] == sha_file(stats_file)
    expert_file = EXPERTS / str(fold) / "expert_aligned"
    assert config["experts"]["fits"][f"{fold}/expert_aligned"] == sha_file(expert_file / "receipt.json")
    stats = read_json(stats_file)
    experts = restore(expert_file, 480, initial(fold))

    def view(panel, ids, rows, measured, source):
        legal = input_bundle(panel, ids, archive, stem, proxy, readers, weights,
                             fold if measured and source else None)
        scales = tuple(legal.past.new_tensor(stats[v]) for v in ("center", "scale"))
        item, expert = packet(legal, scales, metadata(panel, ids, "measured" if measured else "numerical"), experts)
        span, orthogonal = model.replay(item)
        x = panel.data["x"][ids]
        refs = panel.data["refs"]
        state = make_state(x, refs["native"][ids], refs[HISTORY][ids], item, expert, span, orthogonal,
                           aux, rows, measured)
        return state, dict(issued_experts=expert, span_anchor=span, orthogonal_recurrent=orthogonal,
                           frozen_inverse=item.base.fine.data.centers[:, 0], pure_history=refs[HISTORY][ids])

    parts, target = [], []
    for panel, measured, label in ((a, True, "piv"), (b, False, "cfd")):
        ids = pairs[f"index_{label}"].tolist()
        rows = source_rows(pairs[KEY], "real" if measured else "numerical")
        parts.append(view(panel, ids, rows, measured, True)[0])
        target.append(panel.data["y"][ids])
    held, history = [], set(pairs.piv_sha256) | set(pairs.cfd_sha256)
    for panel in panels:
        if panel.scope not in SCOPES:
            continue
        keys = panel.data["rows"].assign(fold=fold)[KEYS].reset_index(drop=True)
        rows = keys.merge(grids[panel.scope], on=KEYS, validate="one_to_one")
        assert rows[KEYS].equals(keys) and set(rows.file).isdisjoint(pairs.file)
        assert history.isdisjoint(tensor_keys(panel.data["x"]))
        state, refs = view(panel, slice(None), rows, panel.scope == SCOPES[0], False)
        held.append((panel, state, refs))
    return join(parts), torch.cat(target), pairs, held, model.weights
