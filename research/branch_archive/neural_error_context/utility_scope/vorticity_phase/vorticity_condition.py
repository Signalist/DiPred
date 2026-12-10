"""Build local phase features from the observations and the issued query."""

import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from direction_data import prepare, subsets, physical
from kinematics_data import digest
from phase_data import identity as phase_identity, reports
from readout_data import FIT, VALID, frozen_state
from strong_center import centered


HERE = Path(__file__).resolve().parent
ARMS = ("paired_phase", "displaced_support", "unsigned_support", "history_query", "zero_phase")
ANCHORS = (7, 11, 15)
QUERY = (3, 9, 17)


def bank(device, dtype):
    grid = torch.arange(-8, 9, device=device, dtype=dtype)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    filters = []
    for wavelength in (8, 16):
        envelope = torch.exp(-(x.square() + y.square()) / (2 * (wavelength / 3) ** 2))
        for coordinate in (x, y):
            ramp = coordinate * (2 * math.pi / wavelength)
            for wave in (ramp.cos(), ramp.sin()):
                kernel = envelope * (wave - (envelope * wave).sum() / envelope.sum())
                filters.append(kernel / kernel.norm())
    return torch.stack(filters)[:, None]


def responses(velocity, kernel):
    dx_v = torch.gradient(velocity[:, 1], dim=(-1,))[0]
    dy_u = torch.gradient(velocity[:, 0], dim=(-2,))[0]
    curl = (dx_v - dy_u).flatten(0, 1)[:, None]
    parts = F.conv2d(F.pad(curl, (4, 8, 4, 8), mode="reflect"), kernel, stride=8)
    parts = parts.unflatten(0, velocity.shape[0:1] + velocity.shape[2:3]).movedim(2, -1)
    real, imag = parts.unflatten(-1, (4, 2)).unbind(-1)
    return torch.complex(real, imag)


def phase_feature(observation, issued, history):
    """Only velocity from the twenty observed frames or a forecast may enter."""
    if observation.ndim != 5 or observation.shape[1:] != (2, 20, 32, 64):
        raise ValueError("expected [N,2,20,32,64] observed velocities")
    kernel = bank(observation.device, observation.dtype)
    seen = responses(observation, kernel)
    scale = .1 * seen.abs().square().mean((1, 2, 3), keepdim=True).sqrt() + 1e-7

    def unit(z):
        return z / (z.abs() + scale)

    t = list(ANCHORS)
    previous = seen[:, [j - 4 for j in t]]
    anchor = seen[:, t]
    target = seen[:, [j + 4 for j in t]]
    expected = 2 * anchor - previous
    support_motion = unit(expected) * unit(anchor).conj()
    support_error = unit(target) * unit(expected).conj()
    strength = (anchor.abs() / scale).log1p()

    last = unit(seen[:, -1:])
    query = unit(responses(issued[:, :, list(QUERY)], kernel)) * last.conj()
    query_history = unit(responses(history[:, :, list(QUERY)], kernel)) * last.conj()

    def vector(z):
        count = z.ndim - 4
        order = (0, count + 1, count + 2, *range(1, count + 1), z.ndim - 1)
        return z.permute(order).flatten(3)

    result = {}
    for arm in ARMS[:-1]:
        motion, error, activity = support_motion, support_error, strength
        now = query_history if arm == "history_query" else query
        if arm == "displaced_support":
            motion, error, activity = (
                x.roll((1, 2), dims=(2, 3)) for x in (motion, error, activity)
            )
        sign = error.imag.abs() if arm == "unsigned_support" else error.imag
        correspondence = now[:, :, None] * motion[:, None].conj()
        result[arm] = torch.cat([vector(z) for z in (
            activity, error.real, sign, motion.real, motion.imag,
            now.real, now.imag, correspondence.real, correspondence.imag,
            correspondence.real * sign[:, None], correspondence.imag * sign[:, None],
        )], -1)
    result["zero_phase"] = torch.zeros_like(result["paired_phase"])
    return result


def records(role, frozen):
    raw = prepare(role)
    ids = subsets(raw, role)
    h = centered(role)["h"]
    offset = 0
    for meta, center, future, scale, parts in reports(role, frozen):
        j = slice(offset, offset + len(meta))
        x = raw["x"][ids[j]].cuda()
        features = phase_feature(x, physical(center), physical(h[j].cuda()))
        shapes, _, context, _, knots = parts
        yield meta, center, future, scale, shapes["center"], context, knots, features
        offset = j.stop
    assert offset == len(ids)


def feature_identity(role):
    return {
        "source_phase": phase_identity(role),
        "vorticity_code": digest(Path(__file__)),
        "new_native_calls": 0,
    }


@torch.inference_mode()
def feature_cache(role, frozen):
    path = Path(os.getenv("DIPRED_VORTICITY_PHASE_CACHE", "/tmp/dipred-vorticity-phase"))
    path.mkdir(parents=True, exist_ok=True)
    receipt = feature_identity(role)
    tag = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:16]
    dest = path / f"{role}_{tag}.pt"
    if dest.is_file():
        cached = torch.load(dest, map_location="cpu")
        assert cached["identity"] == receipt
        return cached
    values = {arm: [] for arm in ARMS[:-1]}
    meta = []
    for rows, _, _, _, _, _, _, features in records(role, frozen):
        meta.extend(rows)
        for arm, cells in values.items():
            assert features[arm].isfinite().all()
            cells.append(features[arm].cpu())
    data = {arm: torch.cat(cells) for arm, cells in values.items()}
    data.update(meta=meta, identity=receipt)
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, tmp)
    tmp.replace(dest)
    print(role, len(meta), data["paired_phase"].shape[-1], flush=True)
    return data


if __name__ == "__main__":
    model = frozen_state()
    for role in FIT + VALID:
        feature_cache(role, model)
