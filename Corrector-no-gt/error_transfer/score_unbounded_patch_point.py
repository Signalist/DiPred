"""Attribute the unbounded coefficient model's gains to temporal memory or transport."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes
from .frozen_unbounded_patch import TAG as HISTORICAL
from .gated_patch_state import STATE
from .score_patch_tracking import summarize, tracking_metrics
from .score_signed_field import evaluate
from .train_gated_patch import paths as gated_paths
from .train_signed_field import R, partitions
from .unbounded_patch_point import (
    ARM, TAG, arm_with_pointwise_state, load_point, load_spatial, paths,
)
from .unbounded_patch_state import TAG as DEVELOPMENT, paths as unbounded_paths

SEEDS = (42, 7)
BASE_ARMS = ("free_spatial", "free_instant", "wide_simple", "simple", "moving", "no_corrector")
COMPARISONS = (
    ("free_spatial", ARM), ("free_spatial", "same_point"), (ARM, "free_instant"),
    ("free_spatial", "free_instant"), ("free_spatial", "wide_simple"), (ARM, "wide_simple"),
)
KEYS = ["condition", "file", "origin", "t"]


def specification():
    weights = {}
    references = {}
    historical = json.loads((R / f"{HISTORICAL}_verification.json").read_text())["results"]
    for seed in SEEDS:
        weights[str(seed)] = {
            str(path.name): sha(path)
            for path in (
                paths(ARM, seed)[0],
                unbounded_paths("free_spatial", seed)[0],
                unbounded_paths("free_instant", seed)[0],
                gated_paths("wide_simple", seed)[0],
            )
        }
        for tag in (DEVELOPMENT, HISTORICAL):
            file = R / f"{tag}_{seed}_windows.csv.gz"
            references[file.name] = sha(file)
            if tag == HISTORICAL:
                assert references[file.name] == historical[file.name]["sha256"]
    code = Path(__file__).parent
    return dict(
        backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), weights=weights, references=references,
        code={name: sha(code / name) for name in (
            Path(__file__).name, "unbounded_patch_point.py", "unbounded_patch_state.py",
            "train_signed_field.py", "score_signed_field.py", "score_patch_tracking.py",
        )},
        seeds=list(SEEDS), comparisons=[list(pair) for pair in COMPARISONS],
        prior_use="Development and historical rollout files were used in the previous range comparison. "
                  "The pointwise control is fitted and selected only on the registered source partitions.",
    )


def prepare_panels():
    _, held = partitions(Episodes("dipred", "fit"))
    dev = Episodes("dipred", "dev")
    test = Episodes("dipred", "test")
    return (
        ("source_selection", "paired400", 400, held),
        ("development", "paired400", 400, dev),
        ("development", "long800", 800, dev),
        ("historical", "paired400", 400, test),
        ("historical", "long800", 800, test),
    )


@torch.no_grad()
def state_response(spatial, same_point):
    device = spatial.basis.device
    generator = torch.Generator(device=device).manual_seed(42)
    shape = (1, STATE, 8, 16)
    driver = torch.randn(shape, device=device, generator=generator)
    previous = torch.randn(shape, device=device, generator=generator)
    pulse = torch.zeros_like(previous)
    pulse[:, 0, 4, 8] = 1.
    responses = {}
    for model in (spatial, same_point):
        cell = model.cell
        mode = model.arm
        delta = cell(driver, previous + pulse, mode) - cell(driver, previous, mode)
        center = delta[:, :, 4, 8].norm().item()
        delta[:, :, 4, 8] = 0.
        responses[mode] = dict(center_l2=center, neighbors_l2=delta.norm().item())
    assert responses["spatial"]["neighbors_l2"] > 0
    assert responses["point"]["neighbors_l2"] == 0 and responses["point"]["center_l2"] > 0
    return responses


def run(seed, native, specification):
    point, point_budget = load_point(seed)
    spatial, spatial_budget = load_spatial(seed)
    for name in ("seed", "steps", "batch", "held", "fit_files", "scale", "parameters",
                 "backbone", "code", "schedule", "calls"):
        assert point_budget[name] == spatial_budget[name], name
    assert point_budget["model_code"] == specification["code"]["unbounded_patch_point.py"]
    models = {ARM: point, "same_point": arm_with_pointwise_state(spatial)}
    pulse = state_response(spatial, models["same_point"])
    metrics = tracking_metrics(spatial.basis)
    base = []
    for tag in (DEVELOPMENT, HISTORICAL):
        path = R / f"{tag}_{seed}_windows.csv.gz"
        assert sha(path) == specification["references"][path.name]
        table = pd.read_csv(path)
        base.append(table[table.arm.isin(BASE_ARMS)])
    reference = pd.concat(base, ignore_index=True)
    rows = []
    for role, panel, horizon, dataset in prepare_panels():
        selection = reference[(reference.dataset == role) & (reference.panel == panel)]
        anchors = selection[selection.arm == "free_spatial"].set_index(KEYS).sort_index()
        cases = dataset.cases(horizon, "dev")
        for arm, model in models.items():
            result = evaluate(native, model, dataset, cases, horizon, arm, extra_metrics=metrics)
            assert anchors.index.is_unique
            assert anchors.index.equals(result.set_index(KEYS).sort_index().index)
            rows.append(result.assign(dataset=role, panel=panel, seed=seed))
        print(seed, role, panel, len(cases), flush=True)
    novel = pd.concat(rows, ignore_index=True)
    path = R / f"{TAG}_{seed}_windows.csv.gz"
    pd.concat((reference, novel), ignore_index=True).to_csv(path, index=False)
    return dict(sha256=sha(path), new_sample_denoiser_calls=4 * len(novel),
                point=point_budget, spatial=spatial_budget, pulse=pulse)


def main(freeze_only):
    lock = R / f"{TAG}_registration.json"
    spec = specification()
    if freeze_only:
        with lock.open("x") as handle:
            json.dump(spec, handle, indent=2)
            handle.write("\n")
        print("registered", sha(lock), flush=True)
        return
    assert spec == json.loads(lock.read_text())
    native = Native()
    verification = {str(seed): run(seed, native, spec) for seed in SEEDS}
    summarize(SEEDS, TAG, COMPARISONS)
    (R / f"{TAG}_verification.json").write_text(
        json.dumps(dict(registration=sha(lock), runs=verification), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze", "score"))
    main(parser.parse_args().task == "freeze")
