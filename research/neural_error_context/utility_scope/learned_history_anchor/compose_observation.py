"""Match perpendicular directions at the same frozen scalar velocity field."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_exact_originals import draws, interval
from blend_state_model import projection
from compose_fields import OUT as COMPOSITION
from fit_anchor import HERE, OUT as FIT, SEEDS, contexts_deploy, contexts_source, packet
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save
from inspect_directions import predict
from issue_anchor import data
from kinematics_data import digest
from score_anchor import KEYS, METRICS, PAIRED, file_view, read
from score_phase import pairs

OUT = HERE / "composition_observation"
ARMS = ("observed_outside", "norm_matched_observed_outside")
REFS = ("scalar_mix", "scalar_plus_outside", "native_free")


def field_rows(scope, r, raw, book, ids, tag, seeds):
    p = packet(raw, book)
    axis, H = p.axis[ids], p.centre[ids]
    y = raw["y"][ids]
    results = []
    for seed in seeds:
        root = FIT / str(seed) / str(tag)
        free = predict(p, "native_free", root / "native_free", ids) - H
        observed = predict(p, "observation_only", root / "observation_only", ids) - H
        scalar = predict(p, "scalar_mix", root / "scalar_mix", ids)
        free -= projection(free, axis)
        observed -= projection(observed, axis)
        original_norm = observed.square().sum((1, 3, 4), keepdim=True).sqrt()
        native_norm = free.square().sum((1, 3, 4), keepdim=True).sqrt()
        assert not ((original_norm == 0) & (native_norm > 1e-8)).any().item()
        scaled = observed * (native_norm / original_norm.clamp_min(1e-20))
        torch.testing.assert_close(scaled.square().sum((1, 3, 4), keepdim=True).sqrt(), native_norm, rtol=5e-6, atol=1e-7)
        rows = []
        for name, action in zip(ARMS, (observed, scaled)):
            output_rows(rows, r.iloc[ids], name, 480, seed, (scalar + action).cpu(), y, H.cpu())
        results.append(pd.DataFrame(rows))
    return pd.concat(results, ignore_index=True).assign(scope=scope)


def score(out, raw, refs):
    table = file_view(pd.concat((raw, refs), ignore_index=True))
    means = table.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    all_stats = pd.concat((table.assign(seed=table.seed.astype(str)), means), ignore_index=True)
    all_stats.groupby([*KEYS[:5], "seed"])[METRICS].mean().reset_index().to_csv(out / "absolute.csv", index=False)
    keys, results = [*KEYS[:4], "seed"], []
    rng, exact = np.random.default_rng(5308), {}
    for group, values in all_stats.groupby(keys):
        arms = {name: p.set_index("file").sort_index() for name, p in values.groupby("arm")}
        for candidate in ARMS:
            a = arms[candidate]
            for ref in REFS:
                b = arms[ref]
                assert a.index.equals(b.index)
                for metric in PAIRED:
                    result = pairs(a, b, metric, rng)
                    n = len(a)
                    if group[-2] == "pooled" and group[-1] == "mean_seed" and 3 <= n <= 10:
                        if n not in exact:
                            exact[n] = draws(n)
                        result["group_lo"], result["group_hi"] = interval(a[metric].to_numpy(), b[metric].to_numpy(), *exact[n])
                    results.append(dict(zip(keys, group), arm=candidate, reference=ref, metric=metric, **result))
    out_rows = pd.DataFrame(results)
    out_rows.to_csv(out / "paired.csv", index=False)
    print(out_rows.query('rate=="pooled" and seed=="mean_seed" and metric=="mse"')[
        ["domain", "panel", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False))


def run(scope, seeds):
    r, data_, stamp = data("source")
    output = OUT / scope
    output.mkdir(parents=True, exist_ok=True)
    rows, parents = [], {}
    stages = range(4) if scope == "source_released" else ("deployment",)
    for tag in stages:
        contexts = contexts_deploy(r, data_, stamp) if tag == "deployment" else contexts_source(r, data_, stamp, tag)
        source = next(x for x in contexts[2] if x[0] == scope)
        rows.append(field_rows(*source[:5], tag, seeds))
        parents[str(tag)] = {str(seed): digest(FIT / str(seed) / str(tag) / "receipt.json") for seed in seeds}
    raw = pd.concat(rows, ignore_index=True)
    ref = read(COMPOSITION / scope, "physical_leads.csv.gz")
    used = ref[ref.arm.isin(REFS) & ref.seed.isin(seeds)]
    raw.to_csv(output / "physical_leads.csv.gz", index=False, compression=GZIP)
    score(output, raw, used)
    save(output, code=digest(Path(__file__)), scope=scope, seeds=list(seeds),
         frozen_fits=parents, source_stamp=stamp, reference=digest(COMPOSITION / scope / "receipt.json"),
         new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("source_released", "development", "simulation"), required=True)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    setup()
    run(args.scope, tuple(dict.fromkeys(args.seeds)))
