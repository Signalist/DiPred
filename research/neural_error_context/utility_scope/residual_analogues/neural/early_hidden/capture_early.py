"""Capture first-stage and final-stage hidden contributions without changing the sampler."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from episode_data import Support
from error_transfer.local_pulse_credit import Trajectory
from error_transfer.reflected_residual_training import Reference
from fit_material import set_device
from flow import CHECKPOINT, PROTOCOL, Native, configure
from frozen_inputs import load_registered
from history_basis import XOnlyCenter
from kinematics_data import digest
from projected_phase import short_issues
from revision_refs import compare_simple
from state_data import CACHE as BASE_CACHE, OUT as BASE_OUT, digest as hash_array

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("DIPRED_EARLY_HIDDEN_CACHE", "/tmp/dipred-early-hidden"))
ROLES = ("fit", "source_selection")
LABELS = (99, 66, 33, 0)
EXTRA = ("clean99", "hidden99", "hidden0")
SIZES = {"fit": 899, "source_selection": 60}


def readout_contrast(layer, upper, clean):
    half = upper.shape[1] // 2
    first = F.conv2d(upper[:, :half], layer.weight[:, :half].contiguous(), padding=layer.padding)
    head_bias = layer.bias.reshape(1, -1, 1, 1)
    return 2 * first + head_bias - clean


@torch.inference_mode()
def capture(native, x, reference=None):
    network = native.net.net
    labels, extras = [], {}

    def incoming(_, args):
        assert args[1].eq(args[1][0]).all()
        labels.append(int(args[1][0]))

    def outgoing(layer, args, clean):
        stage = labels[-1]
        if stage in (LABELS[0], LABELS[-1]):
            contrast = readout_contrast(layer, args[0], clean)
            extras[f"hidden{stage}"] = contrast.unflatten(1, (2, 20)) * native.std
        if stage == LABELS[0]:
            extras["clean99"] = clean.unflatten(1, (2, 20)) * native.std + native.mean

    pre = network.register_forward_pre_hook(incoming)
    post = network.out.register_forward_hook(outgoing)
    try:
        if reference is None:
            with Trajectory(native) as trace:
                b, _ = trace.issue(Reference(None), None, x, 0)
            calls = trace.calls
            refs = {"native": b}
        else:
            refs = reference(x)
            calls = reference.denoises
    finally:
        pre.remove()
        post.remove()
    assert tuple(labels) == LABELS and calls == 4 * len(x)
    assert all(extras[k].shape == x.shape and extras[k].isfinite().all() for k in EXTRA)
    return refs, extras, calls


def same_rows(bank, index, source):
    manifest = json.loads((BASE_OUT / "cache.json").read_text())
    entry = manifest["splits"][source]
    path = BASE_CACHE / f"{source}.pt"
    assert digest(path) == entry["cache"]
    base = torch.load(path, map_location="cpu", weights_only=False)
    tab = pd.DataFrame(base["rows"]).assign(cache_index=lambda frame: frame.index)
    at = index.merge(tab[["file", "origin", "cache_index"]], how="left",
                     on=["file", "origin"], validate="one_to_one")
    assert at.cache_index.notna().all()
    at = at.cache_index.to_numpy()
    assert torch.equal(bank["x"].cpu(), base["x"][at])
    assert torch.equal(bank["y"].cpu(), base["y"][at])
    bank["linear"] = base["linear"][at].cuda()
    return entry["cache"]


@torch.inference_mode()
def official():
    helper, history = Support(), XOnlyCenter()
    roles = []
    for role in ROLES:
        data, index, archive = load_registered((role,), history, helper)
        take = index.domain.eq("source").to_numpy()
        index = index.loc[take].reset_index(drop=True)
        data = {k: v[take] for k, v in data.items()}
        size = SIZES[role]
        assert len(index) == size and index.file.nunique() == (31 if role == "fit" else 15)
        sha = same_rows(data, index, role)
        compare_simple(data)
        data["support"] = torch.cat([short_issues(x, helper) for x in data["x"].split(24)])
        data["persistence"] = data["x"][:, :, -1:].expand_as(data["x"])
        data["past_mean"] = data["x"].mean(2, keepdim=True).expand_as(data["x"])
        roles.append((data, index, {"official": archive, "registered_native_cache": sha, "shape": list(data["x"].shape),
                                   "x_sha": hash_array(data["x"]), "y_sha": hash_array(data["y"])}))
    assert set(roles[0][1].file).isdisjoint(roles[1][1].file)
    return roles


def cache_path(role):
    return CACHE / f"{role}.pt"


@torch.inference_mode()
def build(limit):
    set_device()
    configure()
    assert limit is None or limit > 0
    native = Native()
    table = []
    cache = {}
    for role, (data, index, registered) in zip(ROLES, official()):
        values = {name: [] for name in EXTRA}
        curves = []
        count = min(limit, len(index)) if limit is not None else len(index)
        calls = 0
        for offset in range(0, count, 12):
            stop = min(offset + 12, count)
            refs, extra, updates = capture(native, data["x"][offset:stop].contiguous())
            calls += updates
            diff = (refs["native"] - data["native"][offset:stop]).abs().flatten(1).amax(1)
            assert diff.max() < 1e-4, diff.max().item()
            curves.extend(diff.tolist())
            for name, value in extra.items():
                values[name].append(value.cpu())
            if offset == 0 or stop == count or (offset // 12) % 16 == 0:
                print(role, stop, count, "native forward calls", calls, flush=True)
        rows = index.iloc[:count].assign(native_drift_m_s=curves, denoises_per_issue=4)
        table.append(rows)
        if limit is not None:
            continue
        payload = {k: torch.cat(v) for k, v in values.items()}
        path = cache_path(role)
        tmp = path.with_suffix(f".{os.getpid()}.pt")
        torch.save(payload, tmp)
        tmp.replace(path)
        cache[role] = dict(registered=registered, cache_sha=digest(path), native_calls=calls, windows=count,
                           original_files=rows.file.nunique(), cached_fields=list(payload),
                           max_native_drift_m_s=max(curves))
    if limit is None:
        result = HERE / "archive"
        result.mkdir(exist_ok=True)
        pd.concat(table, ignore_index=True).to_csv(result / "window_binding.csv", index=False)
        receipt = dict(code=digest(Path(__file__)), native_checkpoints={p.name: digest(p) for p in (CHECKPOINT, PROTOCOL)},
                       sampler=list(LABELS), caches=cache, independent_confirmation_opened=0)
        (result / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        x = pd.concat(table)
        print("Pilot native drift", x.native_drift_m_s.max(), flush=True)


def load():
    receipt = json.loads((HERE / "archive" / "receipt.json").read_text())
    assert receipt["code"] == digest(Path(__file__)) and receipt["sampler"] == list(LABELS)
    assert receipt["native_checkpoints"] == {p.name: digest(p) for p in (CHECKPOINT, PROTOCOL)}
    tables = pd.read_csv(HERE / "archive" / "window_binding.csv")
    parts = official()
    for role, (data, index, record) in zip(ROLES, parts):
        cached = receipt["caches"][role]
        stored = tables.loc[tables.role.eq(role)].reset_index(drop=True)
        assert np.array_equal(index[["file", "origin"]], stored[["file", "origin"]])
        assert record["x_sha"] == cached["registered"]["x_sha"]
        assert record["y_sha"] == cached["registered"]["y_sha"]
        assert digest(cache_path(role)) == cached["cache_sha"]
        data.update({k: v.cuda() for k, v in torch.load(cache_path(role), weights_only=True).items()})
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=int, metavar="WINDOWS_PER_ROLE")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    build(args.pilot)
