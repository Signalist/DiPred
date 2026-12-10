"""Enumerate file-bootstrap weights for the small opened development panels."""

import math
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from fit_continuous import HERE
from fit_block_state import SEEDS
from fit_phase import trusted
from kinematics_data import digest

SOURCE = HERE / "transport_score"
OUT = HERE / "original_bootstrap"


def draws(n):
    combinations = list(combinations_with_replacement(range(n), n))
    counts = np.array([np.bincount(c, minlength=n) for c in combinations], dtype=np.int64)
    factorial = np.array([math.factorial(i) for i in range(n+1)], dtype=np.int64)
    frequency = factorial[n] // factorial[counts].prod(1)
    assert frequency.sum() == n ** n
    return counts, frequency


def interval(a, b, counts, weights):
    z = 100 * (1 - (counts @ a) / (counts @ b))
    order = z.argsort()
    cdf = weights[order].cumsum() / weights.sum()
    return z[order[np.searchsorted(cdf, [.025, .975])]]


def run():
    from fit_phase import save

    OUT.mkdir(exist_ok=True)
    trusted(SOURCE, "files.csv.gz")
    table = pd.read_csv(SOURCE / "files.csv.gz").query('domain!="source" and seed=="mean_seed" and checkpoint==480')
    targets = {"causal_direct": ("native", "simple_refit", "strong_direct", "fforma6", "empirical", "strict_history",
                                "signed_selector", "early_axis_scalar"),
               "causal_recurrent": ("causal_direct",)}
    rows = []
    for (domain, panel), part in table.groupby(["domain", "panel"]):
        n = part.file.nunique()
        assert n in (6, 8, 10)
        counts, frequency = draws(n)
        for arm, alternatives in targets.items():
            for ref in alternatives:
                for name in ("mse", "first", "early5", "late5", "dynamic", "lag1", "lag4"):
                    values = part.pivot(index="file", columns="arm", values=name)
                    a, b = values[arm].to_numpy(), values[ref].to_numpy()
                    assert len(a) == n and np.isfinite(a).all() and np.isfinite(b).all() and b.min() > 0
                    lo, hi = interval(a, b, counts, frequency)
                    rows.append(dict(domain=domain, panel=panel, arm=arm, reference=ref, metric=name,
                                     files=n, pct=100*(1-a.mean()/b.mean()), lower=float(lo), upper=float(hi)))
    first = []
    inputs = {}
    for source in ("first_probe", "first_native"):
        inputs[source] = digest(HERE / source / "receipt.json")
        for seed in SEEDS:
            folder = HERE / source / str(seed)
            trusted(folder, "first_physical.csv.gz")
            first.append(pd.read_csv(folder / "first_physical.csv.gz", low_memory=False))
    front = pd.concat(first, ignore_index=True).query('domain!="source" and checkpoint==480')
    for (domain, panel), part in front.groupby(["domain", "panel"]):
        values = part.groupby(["file", "arm"]).mse.mean().unstack()
        n = len(values)
        counts, frequency = draws(n)
        for ref in ("history_query", "history_only", "signed"):
            a, b = values["motion"].to_numpy(), values[ref].to_numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all() and b.min() > 0
            lo, hi = interval(a, b, counts, frequency)
            rows.append(dict(domain=domain, panel=panel, arm="motion", reference=ref, metric="first",
                             files=n, pct=100*(1-a.mean()/b.mean()), lower=float(lo), upper=float(hi)))
    book = pd.DataFrame(rows)
    book.to_csv(OUT / "paired.csv", index=False)
    save(OUT, code=digest(Path(__file__)), input=digest(SOURCE / "receipt.json"), first_inputs=inputs,
         exact_original_bootstrap=True, updates=0, new_native_denoises=0, new_confirmation_opened=0)
    print(book.query('metric=="mse" and reference in ["signed_selector","strict_history","early_axis_scalar","causal_direct"]')
          .round(4).to_string(index=False))


if __name__ == "__main__":
    run()
