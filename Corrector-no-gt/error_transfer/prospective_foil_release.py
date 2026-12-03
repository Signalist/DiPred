"""Confirm frozen Correctors on separately reserved foil trajectories."""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from long_piv.io_data import id_key, inventory
from .data import ROOT
from .foil_archive import part
from .frozen_moving_patch_external import digest
from .late_release_patch_state import ARMS, load_released, paths
from .native_feedback_loss import load_feedback, paths as feedback_paths
from .reflected_residual_training import Reference
from .score_native_feedback_loss import estimate
from .score_patch_tracking import tracking_metrics
from .score_signed_field import PERIODS, evaluate
from .train_signed_field import R, load, paths as simple_paths
from .unbounded_patch_point import load_spatial
from .unbounded_patch_state import paths as prior_paths

TAG = "prospective_foil_release"
DATA = R / f"{TAG}_cohort.json"
LOCK = R / f"{TAG}_registration.json"
SEEDS = (42, 7)
HORIZON = 800
PRIOR = {
    "long_piv/results/freeze.json": ("cohorts", "foil"),
    "conditional_rollout/results/roles.json": ("new_foil",),
    "error_transfer/results/foil_archive_records.json": ("records",),
    "error_transfer/results/simple_res_external_long_freeze.json": ("cases",),
}
USAGE = "complement/results/prior_workspace_usage.csv"
HISTORY = "wake_audit/results/record_history.csv"
COMPARISONS = (
    ("spatial_released", "point_released"), ("spatial_released", "instant_released"),
    ("spatial_released", "wide_released"), ("spatial_released", "free_spatial"),
    ("spatial_released", "simple"), ("spatial_released", "no_corrector"),
    ("free_spatial", "wide_released"), ("free_spatial", "simple"), ("simple", "no_corrector"),
)


def workspace(relative):
    return ROOT.parent / relative


def write_new(path, obj):
    with path.open("x") as handle:
        json.dump(obj, handle, indent=2)
        handle.write("\n")


def pick_metadata():
    named = set()
    for name, keys in PRIOR.items():
        records = json.loads(workspace(name).read_text())
        for key in keys:
            records = records[key]
        named.update(row["file"] for row in records)
    with workspace(USAGE).open() as handle:
        usage = {row["file"]: row for row in csv.DictReader(handle) if row["domain"] == "foil"}
    with workspace(HISTORY).open() as handle:
        history = {row["file"]: row for row in csv.DictReader(handle) if row["domain"] == "foil"}
    deny = ("original_stationary_backbone_train", "backbone_pool", "normalization_all_frames",
            "evaluated", "noise_audit", "recoverability_transfer")
    selected = []
    for file, meta in sorted(inventory("foil").items()):
        ledger = usage[file]
        record = history[file]
        if file in named or any(ledger[key] != "False" for key in deny) or int(ledger["risk_training_windows"]):
            continue
        if record["scored_windows"] != "[]" or record["transfer_scored"] != "False":
            continue
        stride = round(.02 / meta["dt"])
        if stride < 1 or abs(stride * meta["dt"] - .02) > 1.e-6 or (20 + HORIZON - 1) * stride >= meta["dims"][0]:
            continue
        re, angle = id_key(file)
        selected.append(dict(file=file, re=re, angle=angle, stride=stride, start=0,
                             prior_role=ledger["forecast_split"], **meta))
    assert len(selected) >= 4
    write_new(DATA, dict(
        rows=selected, horizon=HORIZON, sample_period=.02,
        source_digests={name: sha(workspace(name)) for name in (*PRIOR, USAGE, HISTORY)},
        scope="Disjoint physical file identifiers from the four earlier archive panels. The workspace "
              "ledger marks zero risk-training windows and no previous score or transfer use. "
              "The prepared files retained earlier development/calibration assignments and their "
              "nominal Reynolds groups have been studied. Metadata selected before velocity access.",
    ))
    print("cohort", len(selected), len({row["re"] for row in selected}), sha(DATA), flush=True)


def weight_paths(seed):
    return {
        "simple": simple_paths("simple", seed)[0],
        "wide_released": feedback_paths("wide_released", seed)[0],
        "free_spatial": prior_paths("free_spatial", seed)[0],
        **{arm: paths(arm, seed)[0] for arm in ARMS},
    }


def specification():
    return dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), data=sha(DATA),
                code=sha(Path(__file__)), seeds=list(SEEDS), comparisons=[list(pair) for pair in COMPARISONS],
                arms=[*weight_paths(SEEDS[0]), "no_corrector"],
                weights={str(seed): {arm: sha(path) for arm, path in weight_paths(seed).items()} for seed in SEEDS})


class NewFoil:
    def __init__(self):
        rows = json.loads(DATA.read_text())["rows"]
        self.rows = []
        self.fields = {}
        self.digests = {}
        for row in rows:
            field = part(row, 0, 20 + HORIZON).cpu()
            file = row["file"]
            self.rows.append(dict(file=file, re=row["re"], start=0))
            self.fields[file] = field
            self.digests[file] = dict(prefix=digest(field[:, :, :20]), future=digest(field[:, :, 20:]))

    def load(self, rows, horizon):
        return torch.cat([self.fields[row["file"]][:, :, :20+horizon] for row in rows]).cuda()


def summarize(data):
    results = []
    for lo, hi in PERIODS:
        columns = ["mse", "lag4", "within", "mean_field"]
        interval = data[(data.t >= lo-1) & (data.t < hi)]
        files = interval.groupby(["condition", "file", "arm"])[columns].mean().unstack()
        regimes = files.groupby(level=0).mean()
        regimes.index = pd.MultiIndex.from_arrays((regimes.index, ["group"]*len(regimes)),
                                                  names=["condition", "file"])
        for metric in columns:
            for arm, control in COMPARISONS:
                table = -regimes[metric]
                paired = table.assign(field_energy=-table[control])
                stats = estimate(paired, arm, control, True)
                stats["groups"] = stats.pop("files")
                results.append(dict(lo=lo, hi=hi, metric=metric, arm=arm, control=control, **stats,
                                    files=len(files), resampling="Re cluster"))
    return pd.DataFrame(results)


def score():
    locked = specification()
    assert locked == json.loads(LOCK.read_text())
    archive = NewFoil()
    native = Native()
    reports, calls = [], {}
    for seed in SEEDS:
        nets = {"simple": load("simple", seed)[0], "wide_released": load_feedback("wide_released", seed)[0],
                "free_spatial": load_spatial(seed)[0], "no_corrector": Reference(None),
                **{arm: load_released(arm, seed)[0] for arm in ARMS}}
        metrics = tracking_metrics(nets["free_spatial"].basis)
        for arm, model in nets.items():
            rows = pd.concat([evaluate(native, model, archive, [case], HORIZON, arm, extra_metrics=metrics)
                              for case in archive.rows], ignore_index=True)
            reports.append(rows.assign(seed=seed, dataset="separate_foil_trajectories", panel="long800"))
        calls[str(seed)] = len(nets)*len(archive.rows)*HORIZON//20*4
        print(seed, len(archive.rows), calls[str(seed)], flush=True)
    data = pd.concat(reports, ignore_index=True)
    output = R / f"{TAG}_windows.csv.gz"
    data.to_csv(output, index=False)
    stats = summarize(data)
    stats.to_csv(R / f"{TAG}_paired.csv", index=False)
    write_new(R / f"{TAG}_verification.json", dict(registration=sha(LOCK), output=sha(output),
                                                   input_digests=archive.digests, calls=calls))
    print(stats.query('metric=="mse" and lo==21 and hi==200').round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cohort", "freeze", "score"))
    task = parser.parse_args().task
    if task == "cohort":
        pick_metadata()
    elif task == "freeze":
        write_new(LOCK, specification())
        print("model lock", sha(LOCK), flush=True)
    else:
        score()
