"""Issue and cache registered windows that have exactly aligned verification times."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from audit_pairs import SHIFTS, content, tag
from cadence_data import Context, Issue, UNIT, acquire, boundaries, lock, registered, unpack
from error_transfer.data import RAW
from external_data import read_window
from history_basis import HISTORY_STATE, XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
from state_data import OUT, LinearStageRelease, load_one, predict_cached


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "records"
CACHE = Path(os.getenv("DIPRED_REVISION_RISK_CACHE", "/tmp/dipred-real-revision-v1"))
ROLES = ("fit", "sim_fit", "source_selection", "sim_validation")
COUNTS = dict(fit=31, sim_fit=48, source_selection=15, sim_validation=8)
REFS = ("native", "simple_refit", "linear", "strong_direct", "strong_state_history", "prior_final",
        "ordinary_logit", "ordinary_ridge", "fforma6", "empirical", "persistence", "past_mean")


def windows(role):
    if role not in ROLES:
        raise ValueError(role)
    if role in ("fit", "source_selection"):
        source = json.loads((OUT / "cache.json").read_text())["splits"][role]["rows"]
        for name in sorted({r["file"] for r in source}, key=tag):
            with h5py.File(RAW / name, "r") as file:
                limit = min(file[k].shape[0] for k in ("u", "v")) - 40 - SHIFTS[-1]
                eligible = [r["origin"] for r in source if r["file"] == name and r["origin"] <= limit]
                base = min(eligible, key=lambda j: tag(f"{name}:{j}"))
                clipped = np.stack([np.stack([file[k][base+s:base+s+40, ::2, ::2] for k in ("u", "v")])
                                    for s in SHIFTS]).astype(np.float32)
            yield dict(role=role, domain="source", file=name, rate=1, dt=None, base=base), torch.from_numpy(clipped)
    else:
        source = [r for r in registered(role) if r["domain"] == "numerical_cylinder"]
        for row in sorted(source, key=lambda v: tag(v["file"])):
            length = (row["dims"][0] + row["stride"]-1)//row["stride"]
            eligible = [b-19 for b in boundaries(length) if 0 <= b-19 <= length-40-SHIFTS[-1]]
            base = min(eligible, key=lambda j: tag(f'{row["file"]}:{j}'))
            clipped, times = read_window(row, [base+s for s in SHIFTS])
            assert np.allclose(np.asarray(times)-times[0], np.asarray(SHIFTS)*row["dt"], atol=3e-5)
            yield dict(role=role, domain=row["domain"], file=row["file"], rate=1, dt=row["dt"], base=base), clipped


class ReferenceIssue:
    """Native and all offline comparators reproduced using the same native trace."""

    def __init__(self):
        self.native = Issue("strong")
        self.context = Context()
        self.history = XOnlyCenter()
        self.linear = LinearStageRelease()
        self.simple = load_one("simple", 42)
        self.denoises = 0

    def __call__(self, x):
        b, trace, linear, self.denoises = acquire(self.native.native, x, self.linear)
        norm = self.native.norm
        v = b + UNIT * unpack(self.native.direct((trace-norm["mean"])/norm["scale"])[0])
        _, refs = self.context(x, b, v, benchmarks=True)
        h, *_ = self.history(x)
        refs["strong_state_history"] = physical(h)
        refs["simple_refit"] = predict_cached(self.simple, self.native.native, x, b)
        refs["linear"] = linear
        return {k: refs[k] for k in REFS}


def identity(role):
    config = lock(role)
    base = json.loads((OUT / "cache.json").read_text())
    return dict(role=role, existing_code_weights=config, measured_cache_manifest=digest(OUT / "cache.json"),
                native_and_release=base["files"], original_native_timesteps=base["sampler"],
                history_state=digest(HISTORY_STATE), input_code=digest(Path(__file__)), start_offsets=SHIFTS)


def role_paths(role):
    origin = identity(role)
    key = hashlib.sha256(json.dumps(origin, sort_keys=True).encode()).hexdigest()[:20]
    return CACHE / f"{role}_{key}.pt", ARCHIVE / f"{role}.json", origin


def inventory(info, u):
    assert u.shape == (3, 2, 40, 32, 64) and u.isfinite().all()
    rows = []
    for j, shift in enumerate(SHIFTS):
        assert torch.equal(u[0, :, shift:], u[j, :, :40-shift])
        rows.append(dict(info, shift=shift, origin=info["base"]+shift, member=0,
                         x_sha=content(u[j, :, :20]), y_sha=content(u[j, :, 20:]),
                         shared_truth_sha=content(u[0, :, 20+shift:])))
    return rows


@torch.inference_mode()
def prepare(role, net):
    target, receipt, origin = role_paths(role)
    if target.is_file() and receipt.is_file():
        saved = json.loads(receipt.read_text())
        assert saved["cache_sha"] == digest(target)
        assert saved["identity"]["input_code"] == origin["input_code"]
        return False
    CACHE.mkdir(parents=True, exist_ok=True)
    ARCHIVE.mkdir(exist_ok=True)
    data = {k: [] for k in ("x", "y", *REFS)}
    rows, denoises = [], 0
    for info, clip in windows(role):
        rows.extend(inventory(info, clip))
        x = clip[:, :, :20].cuda().contiguous()
        refs = net(x)
        assert net.denoises == len(clip) * 4
        denoises += net.denoises
        for k, value in dict(x=clip[:, :, :20], y=clip[:, :, 20:], **refs).items():
            assert torch.isfinite(value).all()
            data[k].append(value.float().cpu())
    count = COUNTS[role]
    assert len(rows) == 3*count and denoises == 12*count
    payload = {"rows": rows, **{k: torch.cat(v) for k, v in data.items()}}
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, temp)
    temp.replace(target)
    pd.DataFrame(rows).to_csv(ARCHIVE / f"{role}_inventory.csv", index=False)
    receipt.write_text(json.dumps(dict(
        role=role, identity=origin, cache=target.name, cache_sha=digest(target),
        input_sha=digest(ARCHIVE / f"{role}_inventory.csv"), windows=len(rows),
        native_denoises=denoises, calls_per_window=4, original_files=count,
    ), indent=2) + "\n")
    print(role, count, "original files;", denoises, "actual denoises", flush=True)
    return True


def load_roles(roles, keys):
    parts, identities = {k: [] for k in keys}, {}
    rows = []
    for role in roles:
        cached, a, _ = role_paths(role)
        record = json.loads(a.read_text())
        assert record["cache_sha"] == digest(cached)
        data = torch.load(cached, map_location="cpu")
        rows.extend(data["rows"])
        for k in keys:
            parts[k].append(data[k])
        identities[role] = record
    return {k: torch.cat(v).cuda() for k, v in parts.items()}, pd.DataFrame(rows), identities


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles", nargs="*", choices=ROLES)
    a = p.parse_args()
    device()
    native_defaults()
    net = ReferenceIssue()
    for r in a.roles or ROLES:
        prepare(r, net)
