"""Match signed-error interventions to the same 960-update chronological model."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import extend_mixed_budget as long
from fit_mixed_native import KEYS, packed, select
import fit_operator
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_temporal_coverage import OUT as ARCHIVE, old_bundles
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "support_budget"
SEEDS = (42, 7, 109)
STEPS = (480, 960)
INTERVENTIONS = {"mixed_abs": torch.abs, "mixed_mispaired": lambda error: error.roll(4, dims=2)}
FROZEN = {"same_weight_reverse_sign": torch.neg, "same_weight_mispaired": INTERVENTIONS["mixed_mispaired"]}


def replace_errors(packet, operation):
    a, e, q, d = packet["features"]
    changed = operation(e)
    assert torch.allclose(e.square().mean(dim=2), changed.square().mean(dim=2), atol=1e-6, rtol=2e-6)
    return dict(packet, features=(a, changed, q, d))


def run(seed, bundle):
    panels, encoded, data, old_data, all_source = bundle
    prior = ARCHIVE / str(seed)
    budget = long.ROOT / f"budget_seed{seed}"
    ledger = checked(prior, "temporal_source.csv")
    target = OUT / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    note = target / "definition.json"
    setup = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "SUPPORT_ABLATION_PROTOCOL.md"),
                 data=data, old=old_data, prior=sha_file(budget / "receipt.json"), seed=seed, steps=list(STEPS),
                 model=sha_file(fit_operator.__file__), training_order=sha_file(long.__file__))
    if note.exists():
        assert read_json(note) == setup
    else:
        write(note, setup)
    stamp = sha_file(note)
    trained, evidence = [], {}
    original = read_json(budget / "receipt.json")["fits"]
    for fold, held in enumerate(FOLDS):
        source = ledger[ledger.scope.eq("mixed") & ledger.fold.eq(fold)][KEYS].reset_index(drop=True)
        assert set(source.group).isdisjoint(held)
        packet = select(all_source, source)
        draws = long.ordered_draws(source, seed + fold)
        base_key = f"{fold}/mixed_signed"
        fit_path = budget / base_key
        assert sha_file(fit_path / "receipt.json") == original[base_key]
        assert draws == read_json(fit_path / "draws.json")
        holdouts = []
        for scope, p, enc in zip(PANEL_NAMES, panels, encoded):
            _, ids = fold_arrays(p["rows"].to_dict("records"), held)
            assert set(source.file).isdisjoint(p["rows"].iloc[ids].file)
            holdouts.append((scope, enc, inputs(p, ids), ids))

        def emit(model, arm, apply, step):
            for scope, enc, metric_context, ids in holdouts:
                y = predict(model, replace_errors(enc, apply), ids, "solve_aligned")
                trained.extend(dict(row, scope=scope) for row in readouts(
                    metric_context, y, arm, step, seed, "numerical", fold))

        for arm, transform in INTERVENTIONS.items():
            key = f"{fold}/{arm}"
            folder = target / key
            fit_operator.train_model(replace_errors(packet, transform), "solve_aligned", seed, draws, folder, stamp, False)
            evidence[key] = sha_file(folder / "receipt.json")
            for step in STEPS:
                emit(restore(folder, step), arm, transform, step)
            print(seed, fold, arm, "support refit complete", flush=True)
        official = restore(fit_path, 960)
        for arm, transform in FROZEN.items():
            emit(official, arm, transform, 960)
    result = pd.DataFrame(trained)
    result = result.assign(first=result.mse.where(result.lead.eq(1)), early5=result.mse.where(result.lead.le(5)),
                           late5=result.mse.where(result.lead.ge(16)))
    ids = ["scope", *KEYS, "arm", "checkpoint"]
    assert not result.duplicated(ids + ["lead"]).any() and result.groupby(ids).lead.nunique().eq(20).all()
    out = target / "physical_leads.csv.gz"
    result.to_csv(out, index=False, compression=GZIP)
    write(target / "receipt.json", dict(definition=stamp, fits=evidence, updates=len(evidence) * STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0, products={out.name: sha_file(out)}))


if __name__ == "__main__":
    fit_operator.STEPS = STEPS
    panels, encoded, data = load_panels()
    original, old_data = old_bundles()
    bundle = (panels, encoded, data, old_data, packed((*encoded, original)))
    for seed in SEEDS:
        run(seed, bundle)
