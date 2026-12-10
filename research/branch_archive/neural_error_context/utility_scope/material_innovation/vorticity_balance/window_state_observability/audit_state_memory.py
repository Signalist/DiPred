"""Measure same-weight dependence on the initialized state across physical lead time."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_identified_transition import pairs, tile
from fit_shared_state import ARMS, OUT, restore
from probe_repeatability import PANEL_NAMES, load_panels
from probe_state import identify
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
METHODS = ("shared_recurrent", "neighbor_recurrent", "local_recurrent")


@torch.inference_mode()
def propagate(model, features, arm):
    observations, error, query, direct = features
    scope, _, destination = ARMS[arm]
    observed = model.error(error).tanh()
    z = tile(observed)[:, :, :, -1:]
    zero = torch.zeros_like(z)
    past = model.drive(observations).tanh()
    source, effect = identify(pairs(observed, False), pairs(past, destination), pairs(observed, True), scope)
    norm = source.square().sum((-1, -2), keepdim=True).sqrt()
    transition = source / (norm / .9).clamp_min(1)
    maximum_singular = torch.linalg.matrix_norm(transition, ord=2, dim=(-1, -2)).mean((1, 2))
    incoming = tile((model.drive(query) + model.native(direct[:, 8:10])).tanh())
    full, neutral = [], []
    for f in (incoming @ effect).split(1, dim=3):
        z = (z @ transition + f).tanh()
        zero = (zero @ transition + f).tanh()
        full.append(z)
        neutral.append(zero)
    state = torch.cat(full, dim=3)
    reset = torch.cat(neutral, dim=3)
    reference = model(*features, arm)[1]
    assert torch.equal(state, reference)
    difference = (state - reset).square().mean((1, 2, 4)).sqrt()
    rms = state.square().mean((1, 2, 4)).sqrt()
    clip_rate = norm.gt(.9).float().mean((1, 2, 3, 4))
    return difference, rms, clip_rate, maximum_singular


@torch.inference_mode()
def run():
    route = OUT / "42"
    inputs, encoded, identity = load_panels()
    rows = []
    integrity = read_json(route / "receipt.json")
    for fold, held in enumerate(FOLDS):
        for arm in METHODS:
            loc = f"{fold}/{arm}"
            assert sha_file(route / loc / "receipt.json") == integrity["fits"][loc]
            model = restore(route / loc, 480)
            for name, panel, bundle in zip(PANEL_NAMES, inputs, encoded):
                _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
                for index in np.array_split(np.asarray(ids), max(1, (len(ids) + 7) // 8)):
                    features = tuple(v[index] for v in bundle["features"])
                    change, state, fraction, spectral = propagate(model, features, arm)
                    values = panel["rows"].iloc[index][["file", "group", "rate", "boundary"]].assign(
                        scope=name, arm=arm, fold=fold, clipped_fraction=fraction.cpu().numpy(),
                        spectral_norm_mean=spectral.cpu().numpy())
                    for t in range(20):
                        rows.append(values.assign(lead=t + 1, state_rms=state[:, t].cpu().numpy(),
                                                  init_change_rms=change[:, t].cpu().numpy()))
    scores = pd.concat(rows, ignore_index=True)
    key = ["scope", "file", "rate", "boundary", "arm"]
    assert not scores.duplicated(key + ["lead"]).any() and scores.groupby(key).lead.nunique().eq(20).all()
    filename = ROOT / "state_memory.csv.gz"
    scores.to_csv(filename, index=False, compression=GZIP)
    summary = scores.groupby(["arm", "file", "lead"])[["init_change_rms", "state_rms", "clipped_fraction", "spectral_norm_mean"]].mean()
    print(summary.groupby(level=["arm", "lead"]).mean().query("lead in [1,5,10,20]").to_string(), flush=True)
    write(ROOT / "state_memory_receipt.json", dict(code=sha_file(__file__), data=identity,
          source=sha_file(route / "receipt.json"), same_weights=True, same_support_fit=True, truth_inputs_to_model=0,
          new_native_denoises=0, new_confirmation_opened=0, products={filename.name: sha_file(filename)}))


if __name__ == "__main__":
    run()
