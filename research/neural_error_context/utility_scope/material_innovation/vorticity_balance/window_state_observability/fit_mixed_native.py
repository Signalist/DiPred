"""Test Native use in the replicated mixed-origin forecast."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from archive_older_sources import ISSUE
from fit_excitation_coverage import STEPS
from fit_operator import predict, restore, train_model
from fit_signed_state import inputs, readouts, schedule
from fit_temporal_coverage import OUT as PRIOR, old_bundles
from local_context_operator import query_features
from probe_repeatability import PANEL_NAMES, load_panels
from regime_data import HISTORY
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import modify

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "mixed_native"
KEYS = ["file", "group", "boundary", "rate"]
ARMS = {
    "mixed_reverse_signed": ("reverse", "solve_aligned"),
    "mixed_mask_signed": ("history", "solve_aligned"),
    "mixed_strict_signed": ("strict", "solve_aligned"),
    "mixed_strict_blank": ("strict", "solve_blank"),
}


def strict_prediction(x, h, bundle):
    last = x[:, :, -1:].expand_as(x)
    cadence = torch.as_tensor(bundle["rows"].rate.to_numpy(), device=x.device)
    # With the same solely observed contrast in both Native slots, the explicit gap is exactly zero.
    q, fields = query_features(x, h, last, last, cadence)
    assert not fields[:, 8:10].any()
    return dict(bundle, c=h, features=(*bundle["features"][:2], q, fields))


def packed(bundles):
    return dict(rows=pd.concat([v["rows"] for v in bundles], ignore_index=True),
                c=torch.cat([v["c"] for v in bundles]), y=torch.cat([v["y"] for v in bundles]),
                features=tuple(torch.cat(a) for a in zip(*(v["features"] for v in bundles))))


def select(block, order):
    rows = block["rows"]
    lookup = rows[KEYS].copy()
    lookup["packet_index"] = range(len(rows))
    hit = order.merge(lookup[KEYS + ["packet_index"]], on=KEYS, how="left", sort=False, validate="one_to_one")
    assert hit.packet_index.notna().all() and len(hit) == len(order)
    ids = hit.packet_index.astype(int).tolist()
    return dict(rows=order, c=block["c"][ids], y=block["y"][ids],
                features=tuple(v[ids] for v in block["features"]))


def run(seed):
    panels, encoded, evidence = load_panels()
    old, identity = old_bundles()
    note = read_json(ISSUE)
    path = CACHE / note["file"]
    assert sha_file(path) == note["tensor"]
    archive = torch.load(path, map_location="cpu", weights_only=False)
    strict_old = strict_prediction(archive["x"].cuda(), archive["refs"][HISTORY].cuda(), old)
    strict_panels = tuple(strict_prediction(e["x"], e["h"], f) for e, f in zip(panels, encoded))
    joined = packed((*encoded, old))
    joined_history = packed((*strict_panels, strict_old))
    assert not joined["rows"].duplicated(KEYS).any()
    assert joined["rows"].equals(joined_history["rows"])
    previous = PRIOR / str(seed)
    order = checked(previous, "temporal_source.csv")
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    definition = out / "definition.json"
    config = dict(
        code=sha_file(__file__), protocol=sha_file(ROOT / "MIXED_NATIVE_PROTOCOL.md"),
        source=sha_file(previous / "receipt.json"), data=evidence, older=identity,
        seed=seed, arms={k: list(v) for k, v in ARMS.items()}, steps=list(STEPS))
    if definition.exists():
        assert read_json(definition) == config
    else:
        write(definition, config)
    results, fits = [], {}
    for fold, held in enumerate(FOLDS):
        index = order[order.fold.eq(fold) & order.scope.eq("mixed")][KEYS].reset_index(drop=True)
        primary = select(joined, index)
        strict = select(joined_history, index)
        schedule_now = schedule(primary, list(range(len(index))), seed + fold)
        expected = previous / str(fold) / "mixed_signed" / "order.json"
        assert schedule_now == read_json(expected)
        holdouts = []
        for scope, panel, base, hx in zip(PANEL_NAMES, panels, encoded, strict_panels):
            _, j = fold_arrays(panel["rows"].to_dict("records"), held)
            assert not set(index.file) & set(panel["rows"].iloc[j].file)
            holdouts.append((scope, inputs(panel, j), j, base, hx))
        for name, (query, support) in ARMS.items():
            location = out / str(fold) / name
            fit = strict if query == "strict" else modify(primary, query)
            train_model(fit, support, seed, schedule_now, location, sha_file(definition), False)
            fits[f"{fold}/{name}"] = sha_file(location / "receipt.json")
            for steps in STEPS:
                model = restore(location, steps, False)
                for scope, meta, ids, base, history in holdouts:
                    features = history if query == "strict" else modify(base, query)
                    result = predict(model, features, ids, support)
                    results.extend(dict(row, scope=scope) for row in readouts(meta, result, name, steps, seed, "numerical", fold))
            print(seed, fold, name, "complete", flush=True)
    readings = pd.DataFrame(results)
    readings = readings.assign(first=readings.mse.where(readings.lead.eq(1)),
                               early5=readings.mse.where(readings.lead.le(5)),
                               late5=readings.mse.where(readings.lead.ge(16)))
    slate = pd.concat([checked(previous, "physical_leads.csv.gz"), readings], ignore_index=True)
    ids = [*KEYS, "scope", "arm", "checkpoint"]
    assert not slate.duplicated(ids + ["lead"]).any() and slate.groupby(ids).lead.nunique().eq(20).all()
    file = out / "physical_leads.csv.gz"
    slate.to_csv(file, index=False, compression=GZIP)
    write(out / "receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits) * STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0, products={file.name: sha_file(file)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    run(parser.parse_args().seed)
