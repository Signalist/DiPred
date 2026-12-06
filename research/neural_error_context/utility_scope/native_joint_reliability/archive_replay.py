"""Recover missing stages for the existing deterministic paired-cadence issue."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch

import stage_data
from cadence_data import LinearStageRelease
from differential_data import scale_history
from direction_data import CAD, by_ref, prepare, subsets
from history_basis import native_defaults
from kinematics_data import device, digest
from state_data import Native, acquire, digest as tensor_hash

HERE = Path(__file__).resolve().parent
ROLES = ("sim_fit", "sim_validation")
CACHE = Path(os.getenv("DIPRED_PAIRED_STAGE_RECOVERY_CACHE", "/tmp/dipred-paired-stage-recovery-v1"))


def paths(role):
    assert role in ROLES
    spec = dict(role=role, recipe=digest(Path(__file__)),
                paired_forecast_identity=digest(CAD / f"{role}_identity.json"),
                paired_receipt=digest(CAD / f"{role}_physical_receipt.csv.gz"),
                upstream_denoiser_and_scaling=stage_data.locked_role(role))
    tag = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    return spec, CACHE / f"{role}_{tag}.pt", HERE / f"{role}_replayed_stages.json"


@torch.inference_mode()
def recover(role):
    specification, cache, receipt = paths(role)
    if cache.is_file() and receipt.is_file():
        report = json.loads(receipt.read_text())
        assert report["archive"] == digest(cache) and report["identity"] == specification
        return
    data = prepare(role)
    ix = subsets(data, role)
    assert len(ix) == len(data["meta"]) and (ix == range(len(ix))).all()
    boxes = []
    traces = []
    references = pd.read_csv(CAD / f"{role}_physical_receipt.csv.gz", low_memory=False)
    pipeline = Native()
    legacy = LinearStageRelease()
    q = by_ref(data["refs"])["native"]
    for start in range(0, len(ix), 8):
        stop = min(start + 8, len(ix))
        x = data["x"][start:stop].cuda().contiguous()
        issued, internal, _, calls = acquire(pipeline, x, legacy)
        assert calls == 4 * len(x)
        must = q[start:stop].cuda()
        assert torch.equal(issued, must), (role, start, float((issued - must).abs().max()))
        _, scale = scale_history(x)
        pack = stage_data.packets(internal, pipeline.std, scale).cpu()
        boxes.append(pack)
        for offset, (a, b, s) in enumerate(zip(x, issued, pack)):
            observed, forecast = tensor_hash(a), tensor_hash(b)
            record = references.iloc[start + offset]
            assert observed == record.x_sha and forecast == record.native_sha
            traces.append(dict(data["meta"][start+offset], x_sha=observed, native_sha=forecast,
                               stage_sha=tensor_hash(s), denoises=4))
        if stop % 128 == 0:
            print("recovered",role,stop,"/",len(ix),flush=True)
    cache.parent.mkdir(exist_ok=True, parents=True)
    ready = cache.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(identity=specification, meta=data["meta"], stage=torch.cat(boxes)), ready)
    ready.replace(cache)
    checks = HERE / f"{role}_replayed_physical.csv.gz"
    pd.DataFrame(traces).to_csv(checks, index=False)
    receipt.write_text(json.dumps(dict(identity=specification, archive=digest(cache),
                                       hashes=digest(checks), rows=len(ix), offline_denoises=4 * len(ix),
                                       issued_output_is_bitwise_equal=True,
                                       independent_trajectories_added=0), indent=2) + "\n")
    print("recovered", role, len(ix), 4 * len(ix), "checked denoises", flush=True)


def load(role, rows, x, q):
    identity, path, receipt = paths(role)
    assert path.is_file() and receipt.is_file(), f"Complete archive replay for {role} first"
    note = json.loads(receipt.read_text())
    assert note["identity"] == identity and note["archive"] == digest(path)
    checks = HERE / f"{role}_replayed_physical.csv.gz"
    assert note["hashes"] == digest(checks)
    reg = pd.read_csv(checks, low_memory=False)
    data = torch.load(path, map_location="cpu")
    assert data["identity"] == identity and data["meta"] == rows
    for field, key in ((x, "x_sha"), (q, "native_sha"), (data["stage"], "stage_sha")):
        assert [tensor_hash(v) for v in field] == reg[key].tolist(), (role, key)
    return data["stage"]


if __name__ == "__main__":
    device()
    native_defaults()
    for r in ROLES:
        recover(r)
