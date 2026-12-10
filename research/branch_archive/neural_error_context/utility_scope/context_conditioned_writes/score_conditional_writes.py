"""Compare conditionally written states on exactly matched physical cases."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from conditional_head import ARMS
from fit_conditional_writes import HERE, OUT as FIT
from fit_phase import GZIP, save
from fit_split_state import BASE
from kinematics_data import digest
from score_blend import KEYS, METRICS, file_view, read
from score_mixed_piv import PIV, SCOPES, group_intervals, raw_view, replay_numeric, replay_piv, scope_folds
from score_split_state import book, comparisons

OUT = HERE / "scores"
RISK = HERE.parent / "mixed_risk_scale" / "fits"
COMPARE = (BASE, "full_one_native", "full_parallel_native", "numeric_one_native", "numeric_parallel_native",
           "physical_common", "native", "simple", "simple_refit", "strong_direct", "direct", "empirical", "fforma12",
           "history_learned", "prior_signed", "ordinary_ridge", "measured_mean", "published_expanded_signed",
           "published_expanded_motion", "full_ensemble", *ARMS)


def conditional(scope, seeds):
    parts, hashes = [], {}
    fixed, prior_receipts = raw_view(scope, seeds, ("full",))
    keys = ["input_sha256", "file", "origin", "checkpoint", "seed", "lead"]
    for s in seeds:
        for fold in scope_folds(scope):
            path = FIT / str(s) / str(fold) / scope
            current = read(path, "physical_leads.csv.gz")
            baseline = current[current.arm.eq(BASE)][keys+["mse"]]
            ref = fixed[fixed.arm.eq(BASE) & fixed.seed.eq(s)][keys+["mse"]]
            placed = baseline.merge(ref, on=keys, validate="one_to_one", suffixes=("","_prior"))
            assert len(placed) == len(baseline)
            np.testing.assert_allclose(placed.mse, placed.mse_prior, atol=2e-9, rtol=2e-6)
            parts.append(current[~current.arm.eq(BASE)])
            hashes[f"{s}/{fold}"] = digest(path / "receipt.json")
    new = pd.concat(parts,ignore_index=True)
    count = new.groupby("arm").seed.nunique()
    present = count.index[count.eq(len(seeds))]
    return pd.concat([fixed,new[new.arm.isin(present)]], ignore_index=True), hashes, prior_receipts


def physical_common(raw, scope):
    if scope not in ("source_released", *PIV):
        return pd.DataFrame(columns=KEYS[:-1]+METRICS)
    refs = []
    for fold in scope_folds(scope):
        path = RISK / str(fold) / scope
        q = read(path, "physical_leads.csv.gz")
        refs.append(q[q.arm.eq("physical_common")])
    prior = pd.concat(refs, ignore_index=True)
    assert set(prior.input_sha256) == set(raw.input_sha256)
    return file_view(prior).drop(columns="seed")


def score(scope, seeds, use_common):
    raw, paths, refs = conditional(scope,seeds)
    actual = book(raw, seeds)
    old = replay_piv(raw, scope, seeds) if scope in PIV else replay_numeric(actual, scope, raw)
    if use_common:
        old = pd.concat((old, physical_common(raw, scope)), ignore_index=True)
    methods = {a:COMPARE for a in ARMS}
    paired = comparisons(actual, old, checks=methods)
    if scope in PIV:
        paired = group_intervals(paired, actual, old, raw)
    path = OUT / ("pilot" if len(seeds)==1 else "repeat") / scope
    path.mkdir(exist_ok=True,parents=True)
    combined = pd.concat((actual, old.assign(seed="reference")), ignore_index=True)
    combined.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    combined.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"absolute.csv",index=False)
    paired.to_csv(path/"paired.csv",index=False)
    save(path, code=digest(Path(__file__)), scope=scope, seeds=list(seeds), new_fits=paths, mixed_refs=refs,
         common_scale_trial_reference=use_common,new_native_denoises=0,new_confirmation_opened=0)
    focus = paired.query('rate=="pooled" and seed=="mean_seed" and checkpoint==1440 and metric=="mse"')
    selected = focus[focus.reference.isin(("full_one_native","local_additive","reflected_product","physical_common"))]
    print(scope, flush=True)
    print(selected[["domain","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--scope", choices=SCOPES, required=True)
    arg.add_argument("--seeds", type=int, nargs="+", default=[42])
    options = arg.parse_args()
    score(options.scope,tuple(options.seeds),len(options.seeds)==1)
