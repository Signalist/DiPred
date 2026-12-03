"""Test isolated coefficient means on common protocol and capacity controls."""
import argparse
import copy
import json

import pandas as pd

from flow import Native, sha
from .centered_patch_rate_state import ARMS, TAG, load_centered
from .data import Episodes
from .frozen_moving_patch_external import Archive
from .frozen_patch_rate_state import TAG as FROZEN
from .patch_rate_state import TAG as PREVIOUS
from .score_patch_rate_state import KEYS, audit_gradient
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .summarize_external_moving_patch import run as summarize_archive
from .train_signed_field import R, partitions

PRIMARY = ARMS[0]
CONTROLS = ("rate_spatial", "latent_spatial", "rate_point", "free_spatial", "wide_simple", "simple", "no_corrector")
COMPARISONS = tuple((PRIMARY, name) for name in (*ARMS[1:], *CONTROLS, "edited_latent", "edited_point"))


def baseline(seed, external):
    if external:
        tag = FROZEN + "_external"
        path = R / f"{tag}_{seed}_windows.csv.gz"
        expected = json.loads((R / f"{tag}_verification.json").read_text())["results"][path.name]["sha256"]
    else:
        path = R / f"{PREVIOUS}_{seed}_windows.csv.gz"
        expected = json.loads((R / f"{PREVIOUS}_{seed}_audit.json").read_text())["windows"]
    assert sha(path) == expected
    old = pd.read_csv(path)
    return old[old.arm.isin(CONTROLS)], expected


def panels(external):
    if external:
        archive = Archive()
        return (("external_archive", "primary200", 200, archive, archive.rows),)
    dev = Episodes("dipred", "dev")
    _, held = partitions(Episodes("dipred", "fit"))
    return tuple(
        (role, panel, horizon, dataset, dataset.cases(horizon, "dev"))
        for role, panel, horizon, dataset in (("source_selection", "paired400", 400, held),
                                              ("development", "paired400", 400, dev),
                                              ("development", "long800", 800, dev))
    )


def candidate(seed, external):
    nets, budgets = {}, {}
    for arm in ARMS:
        nets[arm], budgets[arm] = load_centered(arm, seed)
    previous = json.loads((R / f"{PREVIOUS}_{seed}_audit.json").read_text())["train"]["rate_spatial"]
    for key in ("schedule", "calls", "steps", "batch", "held", "fit_files", "parameters", "backbone", "code"):
        assert all(entry[key] == previous[key] for entry in budgets.values()), key
    if not external:
        for name, mode in (("edited_latent", "latent_spatial"), ("edited_point", "rate_point")):
            model = copy.copy(nets[PRIMARY])
            model.arm = mode
            nets[name] = model
    return nets, budgets


def run(seeds, external):
    native = Native()
    intervals = panels(external)
    tag = TAG + "_external" if external else TAG
    verification = {}
    for seed in seeds:
        nets, budgets = candidate(seed, external)
        reference, digest = baseline(seed, external)
        metrics = tracking_metrics(nets[PRIMARY].basis)
        checks = {}
        if not external:
            _, _, _, ds, cases = intervals[1]
            checks["gradient"] = audit_gradient(native, nets[PRIMARY], ds.load(cases[:1], 40))
        new = []
        for role, panel, horizon, ds, cases in intervals:
            anchors = reference.query('dataset==@role and panel==@panel and arm=="rate_spatial"')
            anchors = anchors.set_index(KEYS).sort_index().index
            for arm, model in nets.items():
                if external:
                    rows = pd.concat([evaluate(native, model, ds, [case], horizon, arm, extra_metrics=metrics)
                                      for case in cases], ignore_index=True)
                else:
                    rows = evaluate(native, model, ds, cases, horizon, arm, extra_metrics=metrics)
                assert rows.set_index(KEYS).sort_index().index.equals(anchors)
                new.append(rows.assign(dataset=role, panel=panel, seed=seed))
            print(seed, role, panel, len(cases), flush=True)
        novel = pd.concat(new, ignore_index=True)
        file = R / f"{tag}_{seed}_windows.csv.gz"
        pd.concat((reference, novel), ignore_index=True).to_csv(file, index=False)
        audit = dict(sha256=sha(file), reference=digest, train=budgets, calls=len(novel)*4, **checks)
        verification[file.name] = audit
        (R / f"{tag}_{seed}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if external:
        (R / f"{tag}_verification.json").write_text(json.dumps(dict(results=verification), indent=2) + "\n")


def main(seeds, external, summary_only):
    if not summary_only:
        run(seeds, external)
    if external:
        comparisons = tuple(c for c in COMPARISONS if not c[1].startswith("edited_"))
        summarize_archive(TAG + "_external", comparisons)
    else:
        summarize(seeds, TAG, COMPARISONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    main(args.seeds, args.external, args.summary)
