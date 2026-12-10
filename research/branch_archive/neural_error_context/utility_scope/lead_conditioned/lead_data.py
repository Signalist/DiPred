"""Construct lawful lead tokens, fixed tangents, and exact training moments."""

import hashlib
import json
import os
from pathlib import Path

import torch

from clock_data import moments, motion_rate
from direction_data import by_ref, prepare, rms, subsets, tiles
from kinematics_data import digest
from phase_data import identity as phase_identity, reports
from readout_data import FIT, VALID, frozen_state
from strong_center import centered


HERE = Path(__file__).resolve().parent
ARMS = ("prefix", "recurrent1", "recurrent4", "history_query", "displaced_support")
FULL = frozenset(("prefix", "recurrent1", "recurrent4", "displaced_support"))


def local_tokens(obs, center, history, native, axes, scale):
    measured = tiles(obs)
    origin = measured[:, -1:]
    lag4 = measured[:, -4:]
    dt = scale[:, None].clamp_min(3e-6)
    elapsed = torch.arange(1, 21, dtype=obs.dtype, device=obs.device)[None, :, None, None]
    age = elapsed * motion_rate(measured)[:, None]

    def describe(field):
        one = field - torch.cat((origin, field[:, :-1]), dim=1)
        four = field - torch.cat((lag4, field[:, :-4]), dim=1)
        shifts = (field - origin, one, four)
        gains = [(rms(x) / dt).log1p() for x in shifts]
        signed = [((x * u).mean(-1) / dt).asinh() for x in shifts for u in axes]
        return torch.stack(gains + signed, dim=-1)

    hs = describe(history)
    phase = torch.stack(((elapsed / 20).expand_as(age), age.log1p()), -1)
    contrast = torch.stack(((rms(native - history) / dt).log1p(),
                            (rms(center - history) / dt).log1p()), -1)
    full = torch.cat((phase, hs, describe(native), describe(center), contrast), -1)
    history_only = torch.cat((phase, hs, hs, hs, torch.zeros_like(contrast)), -1)
    return full, history_only


def select_inputs(context, pure, tokens, history_tokens, arm):
    if arm not in FULL:
        return pure, history_tokens
    if arm == "displaced_support":
        shifted = context[..., 19:43].roll((1, 2), dims=(1, 2))
        context = torch.cat((context[..., :19], shifted, context[..., 43:]), -1)
    return context, tokens


def fields(role, frozen):
    raw = prepare(role)
    indices = subsets(raw, role)
    history = centered(role)["h"]
    offset = 0
    for meta, center, truth, scale, (directions, _, context, pure, _) in reports(role, frozen):
        stop = offset + len(meta)
        j = indices[offset:stop]
        assert [raw["meta"][i] for i in j] == meta
        x = raw["x"][j].cuda()
        native = tiles(by_ref(raw["refs"][j])["native"].cuda())
        h = history[offset:stop].cuda()
        u, v = directions["center"]
        local, only = local_tokens(x, center, h, native, (u, v), scale)
        yield meta, center, truth, scale, (u, v), (context, pure, local, only)
        offset = stop
    assert offset == len(indices)


def identity(role):
    return dict(source=phase_identity(role), code=digest(Path(__file__)), native_calls=0)


@torch.inference_mode()
def cache(role, frozen):
    disk = Path(os.getenv("DIPRED_LEAD_STATE_CACHE", "/tmp/dipred-lead-conditioned"))
    disk.mkdir(exist_ok=True, parents=True)
    note = identity(role)
    tag = hashlib.sha256(json.dumps(note, sort_keys=True).encode()).hexdigest()[:16]
    path = disk / f"{role}_{tag}.pt"
    if path.is_file():
        pack = torch.load(path, map_location="cpu")
        assert pack["identity"] == note
        return pack
    rows, storage = [], {}
    for meta, center, truth, scale, axes, (full, pure, local, only) in fields(role, frozen):
        residual = truth - center
        target, gram = moments(residual, axes)
        batch = dict(full=full, pure=pure, local=local, only=only, scale=scale,
                     target=target, gram=gram, risk=residual.square().mean((2, 3, 4)))
        rows.extend(meta)
        for k, v in batch.items():
            assert v.isfinite().all(), (role, k)
            storage.setdefault(k, []).append(v.cpu())
    pack = dict(meta=rows, identity=note, **{k: torch.cat(v) for k, v in storage.items()})
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(pack, tmp)
    tmp.replace(path)
    print("cached", role, len(rows), flush=True)
    return pack


if __name__ == "__main__":
    frozen = frozen_state()
    for role in FIT + VALID:
        cache(role, frozen)
