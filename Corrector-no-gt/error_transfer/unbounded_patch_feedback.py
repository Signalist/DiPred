"""Decompose the development long-rollout gap into native history and correction effects."""
import json

import numpy as np
import pandas as pd

from flow import Native, sha
from .data import Episodes
from .parent_innovation_denoising_score import gain_difference
from .patch_feedback_split import errors
from .score_signed_field import evaluate
from .score_unbounded_patch_point import DEVELOPMENT, KEYS, SEEDS
from .train_gated_patch import load as load_gated
from .train_signed_field import R
from .unbounded_patch_point import ARM, TAG as POINT_REFERENCE, load_point, load_spatial

TAG = "unbounded_patch_feedback"
COMPARISONS = (("free_spatial", "wide_simple"), ("free_spatial", ARM))
PERIODS = ((1, 20), (21, 200), (201, 400), (401, 800))


def collect(native, dev, cases, seed):
    reference_paths = {
        "free_spatial": R / f"{DEVELOPMENT}_{seed}_windows.csv.gz",
        ARM: R / f"{POINT_REFERENCE}_{seed}_windows.csv.gz",
        "wide_simple": R / f"{DEVELOPMENT}_{seed}_windows.csv.gz",
    }
    models = {
        "free_spatial": load_spatial(seed), ARM: load_point(seed),
        "wide_simple": load_gated("wide_simple", seed),
    }
    rows = []
    for arm, (model, _) in models.items():
        old = pd.read_csv(reference_paths[arm])
        old = old.query('dataset=="development" and panel=="long800" and arm==@arm')
        fresh = evaluate(native, model, dev, cases, 800, arm, extra_metrics=errors)
        expected = old.set_index(KEYS).mse.sort_index()
        observed = fresh.set_index(KEYS).mse.sort_index()
        pd.testing.assert_index_equal(observed.index, expected.index)
        np.testing.assert_allclose(observed, expected, rtol=0., atol=2e-9)
        rows.append(fresh.assign(seed=seed))
    data = pd.concat(rows, ignore_index=True)
    return data, dict(
        calls=4 * len(data), weights={arm: ledger["weight"] for arm, (_, ledger) in models.items()},
        checked={file.name: sha(file) for file in set(reference_paths.values())},
    )


def summarize(data):
    result = []
    values = {"mse": -1, "raw_on_policy": -1, "direct_gain": 1}
    for lo, hi in PERIODS:
        bins = data[(data.t >= lo - 1) & (data.t < hi)]
        per_file = bins.groupby(["condition", "file", "arm"])[list(values)].mean().unstack()
        for candidate, control in COMPARISONS:
            for metric, sign in values.items():
                table = (per_file[metric] * sign).assign(field_energy=per_file["mse"][control])
                result.append(dict(lo=lo, hi=hi, arm=candidate, control=control, term=metric,
                                   **gain_difference(table, candidate, control)))
    summary = pd.DataFrame(result)
    terms = summary.pivot(index=["lo", "hi", "arm", "control"], columns="term", values="delta_pct")
    np.testing.assert_allclose(terms.raw_on_policy + terms.direct_gain, terms.mse, rtol=0., atol=0.001)
    return summary


def main():
    native = Native()
    dev = Episodes("dipred", "dev")
    cases = dev.cases(800, "dev")
    chunks, audits = {}, {}
    for seed in SEEDS:
        chunks[seed], audits[seed] = collect(native, dev, cases, seed)
    data = pd.concat(chunks.values(), ignore_index=True)
    summary = summarize(data)
    path = R / f"{TAG}_42_7_windows.csv.gz"
    data.to_csv(path, index=False)
    summary.to_csv(R / f"{TAG}_42_7_paired.csv", index=False)
    (R / f"{TAG}_42_7_verification.json").write_text(
        json.dumps(dict(sha256=sha(path), runs=audits), indent=2) + "\n"
    )
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
