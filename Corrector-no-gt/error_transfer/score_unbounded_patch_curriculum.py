"""Compare rollout-age curricula and capacity-matched heads on autonomous histories."""
import argparse
import json

import pandas as pd

from flow import Native, sha
from .data import Episodes
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R, load, partitions
from .unbounded_patch_rollout_curriculum import ARMS, TAG, paths
from .unbounded_patch_state import TAG as BASELINE

COMPARISONS = (
    ("spatial_late", "spatial_short"), ("spatial_late", "wide_simple_late"),
    ("spatial_late", "point_late"), ("spatial_late", "wide_simple"), ("spatial_late", "simple"),
    ("spatial_short", "free_spatial"), ("spatial_late", "free_spatial"),
)
KEYS = ["condition", "file", "origin", "t"]


def load_candidates(seed):
    models, ledgers = {}, {}
    for label, (_, arm, factory) in ARMS.items():
        models[label], ledgers[label] = load(arm, seed, factory, paths(label))
    short = ledgers["spatial_short"]
    late = ledgers["spatial_late"]
    for label, ledger in ledgers.items():
        for key in ("calls", "seed", "steps", "batch", "held", "fit_files", "scale", "backbone", "code"):
            assert short[key] == ledger[key], (label, key)
        if label.endswith("_late"):
            assert ledger["schedule"] == late["schedule"], label
    assert short["schedule"] != late["schedule"]
    return models, ledgers


def run(seeds):
    native = Native()
    dev = Episodes("dipred", "dev")
    _, held = partitions(Episodes("dipred", "fit"))
    panels = (("source_selection", "paired400", 400, held),
              ("development", "paired400", 400, dev),
              ("development", "long800", 800, dev))
    for seed in seeds:
        models, ledgers = load_candidates(seed)
        metrics = tracking_metrics(models["spatial_late"].basis)
        previous = R / f"{BASELINE}_{seed}_windows.csv.gz"
        reference = pd.read_csv(previous)
        reference = reference[reference.arm.isin(("free_spatial", "simple", "wide_simple", "no_corrector"))]
        results = []
        for role, panel, horizon, dataset in panels:
            cases = dataset.cases(horizon, "dev")
            anchors = reference.query('dataset==@role and panel==@panel and arm=="free_spatial"')
            anchors = anchors.set_index(KEYS).sort_index().index
            for arm, model in models.items():
                values = evaluate(native, model, dataset, cases, horizon, arm, extra_metrics=metrics)
                assert values.set_index(KEYS).sort_index().index.equals(anchors)
                results.append(values.assign(dataset=role, panel=panel, seed=seed))
            print(seed, role, panel, len(cases), flush=True)
        novel = pd.concat(results, ignore_index=True)
        output = R / f"{TAG}_{seed}_windows.csv.gz"
        pd.concat([reference, novel], ignore_index=True).to_csv(output, index=False)
        (R / f"{TAG}_{seed}_audit.json").write_text(
            json.dumps(dict(train=ledgers, evaluation_sample_denoiser_calls=4 * len(novel),
                            reference=sha(previous), output=sha(output)), indent=2) + "\n"
        )
    summarize(seeds, TAG, COMPARISONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.seeds, TAG, COMPARISONS)
    else:
        run(args.seeds)
