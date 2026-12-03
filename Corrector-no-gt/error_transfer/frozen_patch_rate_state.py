"""Freeze the increment model and its controls before historical and archive replay."""
import argparse
import json
from pathlib import Path

import pandas as pd

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes
from .frozen_moving_patch_external import Archive
from .patch_rate_state import ARMS, load_rate, paths
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_signed_field import R
from .unbounded_patch_point import TAG as HISTORICAL
from .unbounded_patch_transfer_probe import TAG as EXTERNAL

TAG = "frozen_patch_rate_state"
SEEDS = (42, 7)
LOCK = R / f"{TAG}_registration.json"
KEYS = ["condition", "file", "origin", "t"]
HIST_ARMS = ("simple", "wide_simple", "free_spatial", "free_point", "free_instant", "moving", "no_corrector")
EXT_ARMS = tuple(arm for arm in HIST_ARMS if arm != "free_point")
COMPARISONS = tuple(("rate_spatial", arm) for arm in (*HIST_ARMS, "latent_spatial", "rate_point"))


def specification():
    hist = json.loads((R / f"{HISTORICAL}_verification.json").read_text())["runs"]
    references = {}
    for seed in SEEDS:
        file = R / f"{HISTORICAL}_{seed}_windows.csv.gz"
        references[file.name] = sha(file)
        assert references[file.name] == hist[str(seed)]["sha256"]
        ext = R / f"{EXTERNAL}_{seed}_windows.csv.gz"
        references[ext.name] = sha(ext)
    return dict(
        seeds=list(SEEDS), backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)),
        model_code=sha(Path(__file__).with_name("patch_rate_state.py")),
        weights={str(s): {a: sha(paths(a, s)[0]) for a in ARMS} for s in SEEDS},
        references=references, horizons=[400, 800], external_horizon=200,
        prior_use="Historical and external trajectories have been used by earlier models. "
                  "None was used to fit or select these frozen increment model weights.",
    )


def score_group(native, net, cases, dataset, horizon, arm, metrics, anchors, singleton):
    if singleton:
        output = pd.concat([evaluate(native, net, dataset, [case], horizon, arm, extra_metrics=metrics)
                            for case in cases], ignore_index=True)
    else:
        output = evaluate(native, net, dataset, cases, horizon, arm, extra_metrics=metrics)
    assert output.set_index(KEYS).sort_index().index.equals(anchors)
    return output


def run(external=False):
    spec = specification()
    assert spec == json.loads(LOCK.read_text())
    native = Native()
    dataset = Archive() if external else Episodes("dipred", "test")
    tag = TAG + ("_external" if external else "_historical")
    prior = EXTERNAL if external else HISTORICAL
    controls = EXT_ARMS if external else HIST_ARMS
    role = "external_archive" if external else "historical"
    verification = {}
    for seed in SEEDS:
        nets = {arm: load_rate(arm, seed)[0] for arm in ARMS}
        metrics = tracking_metrics(nets["rate_spatial"].basis)
        file = R / f"{prior}_{seed}_windows.csv.gz"
        assert sha(file) == spec["references"][file.name]
        baseline = pd.read_csv(file)
        baseline = baseline[baseline.arm.isin(controls)]
        panels = (("primary200", 200, dataset.rows),) if external else tuple(
            (label, horizon, dataset.cases(horizon, "dev")) for label, horizon in (("paired400", 400), ("long800", 800))
        )
        if external:
            baseline = baseline.assign(dataset=role, panel="primary200", seed=seed)
        else:
            baseline = baseline[baseline.dataset == role]
        results = []
        for panel, horizon, cases in panels:
            anchors = baseline.query('panel==@panel and arm=="free_spatial"').set_index(KEYS).sort_index().index
            for arm, model in nets.items():
                rows = score_group(native, model, cases, dataset, horizon, arm, metrics, anchors, external)
                results.append(rows.assign(dataset=role, panel=panel, seed=seed))
            print(tag, seed, panel, len(cases), flush=True)
        novel = pd.concat(results, ignore_index=True)
        path = R / f"{tag}_{seed}_windows.csv.gz"
        pd.concat([baseline, novel], ignore_index=True).to_csv(path, index=False)
        verification[path.name] = dict(sha256=sha(path), calls=len(novel) * 4)
    summarize(SEEDS, tag, tuple(c for c in COMPARISONS if c[1] in (*controls, *ARMS)))
    (R / f"{tag}_verification.json").write_text(
        json.dumps(dict(registration=sha(LOCK), results=verification), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze", "historical", "external"))
    task = parser.parse_args().task
    if task == "freeze":
        with LOCK.open("x") as out:
            json.dump(specification(), out, indent=2)
            out.write("\n")
        print("locked", sha(LOCK), flush=True)
    else:
        run(external=task == "external")
