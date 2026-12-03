"""Score the successor loss and separate native feedback from direct correction."""
import argparse
import json

import numpy as np
import pandas as pd

from flow import Native, sha
from .data import Episodes
from .frozen_moving_patch_external import Archive
from .frozen_patch_rate_state import TAG as FROZEN
from .native_feedback_loss import ARMS, TAG, load_feedback
from .parent_innovation_denoising_score import gain_difference
from .patch_feedback_split import errors
from .patch_rate_state import TAG as PREVIOUS, load_rate
from .score_patch_tracking import tracking_metrics
from .score_signed_field import PERIODS, evaluate
from .train_gated_patch import load as load_gated
from .train_signed_field import R, partitions

KEYS = ["condition", "file", "origin", "t"]
COMPARISONS = (
    ("rate_native", "rate_released"), ("rate_native", "rate_spatial"),
    ("rate_released", "rate_spatial"), ("wide_native", "wide_released"),
    ("wide_native", "wide_simple"), ("wide_released", "wide_simple"),
    ("rate_native", "wide_native"), ("rate_native", "wide_simple"),
    ("rate_native", "free_spatial"), ("rate_native", "simple"), ("rate_native", "no_corrector"),
    ("rate_released", "wide_released"), ("rate_released", "wide_simple"),
    ("rate_released", "free_spatial"), ("free_spatial", "wide_released"),
)
TERMS = ("mse", "raw_on_policy", "direct_gain", "mean_field", "within", "lag4")


def baseline(seed, external):
    if external:
        name = FROZEN + "_external"
        path = R / f"{name}_{seed}_windows.csv.gz"
        expected = json.loads((R / f"{name}_verification.json").read_text())["results"][path.name]["sha256"]
    else:
        path = R / f"{PREVIOUS}_{seed}_windows.csv.gz"
        expected = json.loads((R / f"{PREVIOUS}_{seed}_audit.json").read_text())["windows"]
    assert sha(path) == expected
    return pd.read_csv(path), expected


def load_arms(seed):
    arms = {arm: load_feedback(arm, seed) for arm in ARMS}
    arms["rate_spatial"] = load_rate("rate_spatial", seed)
    arms["wide_simple"] = load_gated("wide_simple", seed)
    metadata = {arm: ledger for arm, (_, ledger) in arms.items()}
    for arm, ledger in metadata.items():
        original = "rate_spatial" if arm.startswith("rate_") else "wide_simple"
        for name in ("calls", "schedule", "steps", "batch", "held", "fit_files", "parameters", "backbone", "code"):
            assert ledger[name] == metadata[original][name], (arm, name)
    return {arm: model for arm, (model, _) in arms.items()}, metadata


def intervals(external):
    if external:
        archive = Archive()
        return (("external_archive", "primary200", 200, archive, archive.rows),)
    dev = Episodes("dipred", "dev")
    _, held = partitions(Episodes("dipred", "fit"))
    return tuple(
        (role, panel, horizon, ds, ds.cases(horizon, "dev"))
        for role, panel, horizon, ds in (("source_selection", "paired400", 400, held),
                                         ("development", "paired400", 400, dev),
                                         ("development", "long800", 800, dev))
    )


def collect(seeds, external):
    native = Native()
    panels = intervals(external)
    tag = TAG + "_external" if external else TAG
    for seed in seeds:
        nets, ledger = load_arms(seed)
        tracking = tracking_metrics(nets["rate_native"].basis)

        def metrics(predicted, raw, truth):
            return {**tracking(predicted, raw, truth), **errors(predicted, raw, truth)}

        archived, digest = baseline(seed, external)
        previous = archived[archived.arm.isin(("free_spatial", "simple", "no_corrector"))]
        results = []
        for role, panel, horizon, dataset, cases in panels:
            reference = archived.query('dataset==@role and panel==@panel')
            anchors = reference.query('arm=="rate_spatial"').set_index(KEYS).mse.sort_index()
            for arm, model in nets.items():
                batches = [[case] for case in cases] if external else [cases]
                data = pd.concat([evaluate(native, model, dataset, batch, horizon, arm, extra_metrics=metrics)
                                  for batch in batches], ignore_index=True)
                scores = data.set_index(KEYS).mse.sort_index()
                pd.testing.assert_index_equal(scores.index, anchors.index)
                if arm in ("rate_spatial", "wide_simple"):
                    stock = reference.query('arm==@arm').set_index(KEYS).mse.sort_index()
                    np.testing.assert_allclose(scores, stock, rtol=0., atol=2.e-9)
                results.append(data.assign(dataset=role, panel=panel, seed=seed))
            print(seed, role, panel, len(cases), flush=True)
        output = R / f"{tag}_{seed}_windows.csv.gz"
        new = pd.concat(results, ignore_index=True)
        pd.concat([previous, new], ignore_index=True).to_csv(output, index=False)
        (R / f"{tag}_{seed}_audit.json").write_text(
            json.dumps(dict(windows=sha(output), reference=digest, train=ledger, calls=len(new)*4), indent=2) + "\n"
        )


def estimate(table, candidate, control, external):
    if not external:
        return gain_difference(table, candidate, control)
    assert table.index.get_level_values("condition").is_unique
    entries = table[[candidate, control, "field_energy"]].to_numpy()
    samples = np.random.default_rng(679).integers(len(entries), size=(10000, len(entries)))
    x, y, norm = entries[samples].mean(axis=1).T
    lo, hi = np.quantile(100*(x-y)/norm, (.025, .975))
    a, b, scale = entries.mean(axis=0)
    return dict(delta_pct=100*(a-b)/scale, p025=lo, p975=hi,
                files=len(entries), better=int((entries[:, 0] > entries[:, 1]).sum()))


def summarize(seeds, external, *, tag=None, comparisons=COMPARISONS):
    if tag is None:
        tag = TAG + "_external" if external else TAG
    tables = []
    for seed in seeds:
        path = R / f"{tag}_{seed}_windows.csv.gz"
        audit = json.loads((R / f"{tag}_{seed}_audit.json").read_text())
        assert sha(path) == audit["windows"]
        tables.append(pd.read_csv(path))
    data = pd.concat(tables, ignore_index=True)
    report = []
    for (cohort, panel), table in data.groupby(["dataset", "panel"]):
        for lo, hi in PERIODS:
            subset = table[(table.t>=lo-1)&(table.t<hi)]
            if not len(subset) or subset.t.max() != hi-20:
                continue
            per_file = subset.groupby(["condition", "file", "arm"])[list(TERMS)].mean().unstack()
            for candidate, control in comparisons:
                for metric in TERMS:
                    values = per_file[metric]
                    if values[[candidate, control]].isna().any().any():
                        continue
                    sign = 1 if metric == "direct_gain" else -1
                    base = values[control] if metric == "lag4" else per_file.mse[control]
                    stats = estimate((values*sign).assign(field_energy=base), candidate, control, external)
                    report.append(dict(dataset=cohort, panel=panel, lo=lo, hi=hi, metric=metric,
                                       arm=candidate, control=control, **stats))
    result = pd.DataFrame(report)
    decomposition = result.pivot(index=["dataset", "panel", "lo", "hi", "arm", "control"],
                                 columns="metric", values="delta_pct").dropna(
                                     subset=["mse", "raw_on_policy", "direct_gain"]
                                 )
    np.testing.assert_allclose(decomposition.mse, decomposition.raw_on_policy + decomposition.direct_gain,
                               rtol=0., atol=1.e-3)
    name = "_".join(map(str, seeds))
    result.to_csv(R / f"{tag}_{name}_paired.csv", index=False)
    print(result.query('lo==21 and hi==200 and metric in ["mse","raw_on_policy","direct_gain"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    if not args.summary:
        collect(args.seeds, args.external)
    summarize(args.seeds, args.external)
