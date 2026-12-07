"""Match the Native counterfactuals to the existing 960-update mixed-origin heads."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from archive_older_sources import ISSUE
import extend_mixed_budget as trainer
from fit_mixed_native import ARMS, KEYS, OUT as PREVIOUS, packed, select, strict_prediction
from fit_operator import predict
from fit_signed_state import inputs, readouts
from fit_temporal_coverage import OUT as COVERAGE, old_bundles
from probe_repeatability import PANEL_NAMES, load_panels
from regime_data import HISTORY
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import modify


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "native_budget"
SEEDS = (42, 7, 109)


def sources(panels, encoded):
    old, older_identity = old_bundles()
    issue = read_json(ISSUE)
    file = CACHE / issue["file"]
    assert sha_file(file) == issue["tensor"]
    archive = torch.load(file, map_location="cpu", weights_only=False)
    for key in KEYS:
        assert old["rows"][key].tolist() == [row[key] for row in archive["rows"]]
    old_history = strict_prediction(archive["x"].cuda(), archive["refs"][HISTORY].cuda(), old)
    histories = tuple(strict_prediction(p["x"], p["h"], q) for p, q in zip(panels, encoded))
    all_inputs = packed((*encoded, old))
    all_history = packed((*histories, old_history))
    assert all_inputs["rows"][KEYS].equals(all_history["rows"][KEYS])
    assert not all_inputs["rows"].duplicated(KEYS).any()
    return all_inputs, all_history, histories, older_identity


def run(seed):
    trainer.SEED = seed
    panels, encoded, evidence = load_panels()
    all_inputs, all_history, histories, previous = sources(panels, encoded)
    roster = checked(COVERAGE / str(seed), "temporal_source.csv")
    baseline = PREVIOUS / str(seed)
    native = trainer.ROOT / f"budget_seed{seed}"
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    definition = out / "definition.json"
    identity = dict(code=sha_file(__file__), training_code=sha_file(trainer.__file__),
                    protocol=sha_file(ROOT / "NATIVE_BUDGET_PROTOCOL.md"), data=evidence, older=previous,
                    old_controls=sha_file(baseline / "receipt.json"), native_960=sha_file(native / "receipt.json"),
                    seed=seed, updates=trainer.UPDATES, arms={key: list(value) for key, value in ARMS.items()})
    if definition.exists():
        assert read_json(definition) == identity
    else:
        write(definition, identity)

    controls = read_json(baseline / "receipt.json")["fits"]
    results, fits, parities = [], {}, []
    for fold, held in enumerate(FOLDS):
        order = roster[roster.fold.eq(fold) & roster.scope.eq("mixed")][KEYS].reset_index(drop=True)
        assert set(order.group).isdisjoint(held)
        primary = select(all_inputs, order)
        strict = select(all_history, order)
        draws = trainer.ordered_draws(order, seed + fold)
        assert draws == read_json(native / str(fold) / "mixed_signed" / "draws.json")
        holdouts = []
        for scope, panel, full, history in zip(PANEL_NAMES, panels, encoded, histories):
            _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
            assert set(order.file).isdisjoint(panel["rows"].iloc[ids].file)
            holdouts.append((scope, inputs(panel, ids), ids, full, history))
        for arm, (intervention, support) in ARMS.items():
            key = f"{fold}/{arm}"
            original = baseline / key
            assert sha_file(original / "receipt.json") == controls[key]
            assert draws[:480] == read_json(original / "order.json")
            donor = strict if intervention == "strict" else modify(primary, intervention)
            net, actual, delta, rms = trainer.fit(donor, draws, original, arm, out / key, sha_file(definition))
            assert actual == support
            fits[key] = sha_file(out / key / "receipt.json")
            parities.append(dict(fold=fold, arm=arm, parameter_max_delta=delta, max_physical_rms_m_s=rms))
            for scope, meta, ids, full, history in holdouts:
                fields = history if intervention == "strict" else modify(full, intervention)
                point = predict(net, fields, ids, support)
                results.extend(dict(r, scope=scope) for r in readouts(
                    meta, point, arm, trainer.UPDATES, seed, "numerical", fold))
            print(seed, fold, arm, "native control complete", flush=True)
    result = pd.DataFrame(results)
    result = result.assign(first=result.mse.where(result.lead.eq(1)), early5=result.mse.where(result.lead.le(5)),
                           late5=result.mse.where(result.lead.ge(16)))
    ids = ["scope", *KEYS, "arm", "checkpoint"]
    assert not result.duplicated(ids + ["lead"]).any() and result.groupby(ids).lead.nunique().eq(20).all()
    metrics = out / "physical_leads.csv.gz"
    parity = out / "training_prefix_parity.csv"
    result.to_csv(metrics, compression=GZIP, index=False)
    pd.DataFrame(parities).to_csv(parity, index=False)
    write(out / "receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits) * trainer.UPDATES,
          training_prefix_replay_updates=len(fits) * 480, new_native_denoises=0, new_confirmation_opened=0,
          products={r.name: sha_file(r) for r in (metrics, parity)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    for seed in parser.parse_args().seeds:
        run(seed)
