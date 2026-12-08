"""Create and verify a frozen single-trajectory source cache for the registered clocks."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from dataset_v5 import LOCAL, ROOT
from error_transfer.single_window_residual import checkpoint as simple_checkpoint
from external_data import read_window
from fit_dynamic import setup
from fit_phase import save, trusted
from fit_state import WEIGHTS, path as fit_path, restored
from kinematics_data import digest
from preflight_sim_source import read
from prepare_members import hash_array
from register_clock import OUT as REGISTRATION
from state_data import CHECKPOINT, UNIT, LinearStageRelease, Native, acquire, load_one, predict_cached, unpack
from verify_clock import OUT as VERIFIED

HERE = Path(__file__).resolve().parent
OUT = HERE / "source_clock"
FIELDS = ("x", "y", "b", "v", "linear", "simple")


def verified_pairs():
    trusted(REGISTRATION, "registered.csv")
    trusted(VERIFIED, "alignment.csv")
    join = ["file", "boundary_rank", "raw_boundary", "rate", "dt", "origin"]
    a = pd.read_csv(REGISTRATION / "registered.csv")
    b = pd.read_csv(VERIFIED / "alignment.csv")
    rows = a.merge(b, on=join, validate="one_to_one")
    assert len(rows) == len(a) == len(b) == 32
    assert not rows[["protected_windows", "protected_frames"]].to_numpy().any()
    return rows.sort_values(["file", "rate", "boundary_rank"]).reset_index(drop=True)


@torch.inference_mode()
def issue(x, net, linear, direct, simple, stats):
    assert x.shape[1:] == (2, 20, 32, 64)
    b, features, l, calls = acquire(net, x, linear)
    v = b + UNIT * unpack(direct((features-stats["mean"])/stats["scale"])[0])
    return dict(x=x.cpu(), b=b.cpu(), v=v.cpu(), linear=l.cpu(),
                simple=predict_cached(simple, net, x, b).cpu()), calls


def record_fields(fields, item):
    assert set(fields) == set(FIELDS)
    for k, value in fields.items():
        assert value.shape == (2, 20, 32, 64) and bool(value.isfinite().all()), (k, item.file, item.origin)
    assert hash_array(fields["x"].contiguous()) == item.input_sha256
    assert hash_array(fields["y"].contiguous()) == item.target_sha256
    assert hash_array(fields["x"][:, -1].contiguous()) == item.last_sha256


def finalize(rows, tensors, charged, payload, base_manifest, manifest, base, simple_sha, recovered=False):
    for j, item in enumerate(rows.itertuples()):
        record_fields({k: v[j] for k, v in tensors.items()}, item)
    assert charged == int(rows.native_budget.sum()) == 64
    assert rows.input_sha256.nunique() == len(rows)
    for k in ("b", "v", "linear", "simple"):
        rows[f"{k}_sha256"] = [hash_array(v.contiguous()) for v in tensors[k]]
    rows.to_csv(OUT / "inventory.csv", index=False)
    save(OUT, code=digest(Path(__file__)), protocol=digest(HERE / "PROTOCOL.md"),
         verified=digest(VERIFIED / "receipt.json"), old_manifest=digest(base_manifest),
         raw_manifest=digest(manifest), native=base["DiPred"], sampler=base["sampler"],
         issue_code=digest(Path(__import__("state_data").__file__)),
         direct=base["source_weights"], normalization=digest(WEIGHTS / "normalization.pt"),
         simple=simple_sha, velocity_cache=payload.name, velocity_sha256=digest(payload),
         windows=len(rows), reused=int(rows.cache_reuse_at_exact_start.sum()), new_native_denoises=charged,
         calls_per_new_window=4, inference_budget=4, new_confirmation_opened=0, recovered_issued_payload=recovered)


def run(recover=False):
    setup()
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    rows = verified_pairs()
    cached = LOCAL / "staged_clock_query"
    cached.mkdir(exist_ok=True)
    payload = cached / "source_clock.pt"
    if (OUT/"receipt.json").exists() and payload.exists():
        h = trusted(OUT, "inventory.csv")
        assert h["velocity_sha256"] == digest(payload)
        print("Reused verified source clock cache", flush=True)
        return

    base_manifest = ROOT / "sim_fit_cache.json"
    base = json.loads(base_manifest.read_text())
    assert base["DiPred"] == digest(CHECKPOINT) and base["sampler"] == [99, 66, 33, 0]
    assert base["source_weights"] == digest(fit_path("direct_long", 42))
    manifest = ROOT / "reservation.json"
    simple_sha = digest(simple_checkpoint("simple", 42))
    if recover:
        prior = pd.read_csv(OUT / "inventory.csv")
        pd.testing.assert_frame_equal(prior[rows.columns], rows)
        tensors = torch.load(payload, map_location="cpu", weights_only=True)
        finalize(rows, tensors, int(rows.native_budget.sum()), payload, base_manifest, manifest, base, simple_sha,
                 recovered=True)
        print("Finalized the prior issued tensors without repeating denoising", flush=True)
        return
    if payload.is_file():
        raise FileExistsError(f"Inspect the previously issued cache before repeating a Native trajectory: {payload}")
    selected = set(rows.file)
    book = {x["file"]: x for x in json.loads(manifest.read_text())["panels"]["sim_fit"]
            if x["domain"] == "numerical_cylinder" and x["file"] in selected}
    old = {(x["file"], x["rate"]): x for x in base["records"]
           if x["domain"] == "numerical_cylinder" and x["file"] in selected}
    net, linear = Native(), LinearStageRelease()
    direct, simple = restored("direct_long", 42), load_one("simple", 42)
    stats = torch.load(WEIGHTS / "normalization.pt", map_location="cuda", weights_only=True)
    cache, charged = {}, 0
    for (file, rate), cohort in rows.groupby(["file", "rate"]):
        released = old[(file, rate)]
        assert set(cohort.old_source_cache_sha256) == {released["sha256"]}
        if cohort.cache_reuse_at_exact_start.any():
            old_path = LOCAL / "sim_fit" / released["cache"]
            values = read(old_path, released)
            for row in cohort[cohort.cache_reuse_at_exact_start].itertuples():
                pos = released["origins"].index(row.origin)
                fields = {k: values[k][pos].contiguous() for k in FIELDS}
                record_fields(fields, row)
                cache[row.Index] = fields
        missing = cohort[~cohort.cache_reuse_at_exact_start]
        if len(missing):
            spec = dict(book[file], stride=book[file]["stride"]*rate, dt=book[file]["dt"]*rate)
            data, _ = read_window(spec, missing.origin.to_list())
            observed = data[:, :, :20].contiguous()
            truth = data[:, :, 20:].contiguous()
            for row in missing.itertuples():
                idx = missing.index.get_loc(row.Index)
                assert hash_array(observed[idx]) == row.input_sha256
                assert hash_array(truth[idx]) == row.target_sha256
            values, calls = issue(observed.cuda(), net, linear, direct, simple, stats)
            assert calls == 4*len(missing)
            charged += calls
            for row in missing.itertuples():
                idx = missing.index.get_loc(row.Index)
                fields = {**{k: x[idx].contiguous() for k, x in values.items()}, "y": truth[idx]}
                record_fields(fields, row)
                cache[row.Index] = fields
        print(file, int(rate), len(cohort)-len(missing), "reused", len(missing), "issued", flush=True)

    tensors = {k: torch.stack([cache[j][k] for j in range(len(rows))]) for k in FIELDS}
    temp = payload.with_suffix(".tmp")
    torch.save(tensors, temp)
    temp.replace(payload)
    finalize(rows, tensors, charged, payload, base_manifest, manifest, base, simple_sha)


def load_clock():
    receipt = trusted(OUT, "inventory.csv")
    payload = LOCAL / "staged_clock_query" / receipt["velocity_cache"]
    assert digest(payload) == receipt["velocity_sha256"]
    rows = pd.read_csv(OUT / "inventory.csv")
    tensors = torch.load(payload, map_location="cpu", weights_only=True)
    for j, item in enumerate(rows.itertuples()):
        record_fields({k: v[j] for k, v in tensors.items()}, item)
        for k in ("b", "v", "linear", "simple"):
            assert hash_array(tensors[k][j].contiguous()) == getattr(item, f"{k}_sha256")
    return rows, tensors


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--recover-issued", action="store_true")
    args = cli.parse_args()
    run(args.recover_issued)
