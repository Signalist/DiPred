"""Local response statistics from causal backtests inside a measured window."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
SIGNED = SCOPE / "signed_transfer"
STATE = SCOPE / "residual_state"
sys.path[:0] = [str(SIGNED), str(STATE)]
from direction_data import CAD, FIT, VALID, device, file_hash, prepare, subsets, tiles, rms, dot
from differential_data import Support
from strong_center import centered, ANCHOR

EPISODES = (8, 12, 16)
HORIZON = 4
NKEY = 9
CACHE = Path(os.getenv("DIPRED_DIRECTION_ADAPTATION_CACHE", "/tmp/dipred-direction-adaptation-v1"))
PACKETS = ("key", "gram", "cross", "displaced")


def components(v):
    return v.unflatten(-1, (2, 64))


def prefix_units(x):
    frame = tiles(x)
    motion = frame[:, -8:].diff(dim=1).square().mean((1, 4)).sqrt()
    level = (frame - frame.mean(1, keepdim=True)).square().mean((1, 4)).sqrt()
    across = motion.square().mean((1, 2), keepdim=True).sqrt()
    return torch.maximum(torch.maximum(motion, .20 * level), .04 * across).clamp_min(3e-6)


def normalized(v, scale):
    return (v / scale[..., None]).clamp(-8, 8)


def descriptor(prefix, fx, difference, scale, neural):
    z = tiles(prefix)
    last = z[:, -1:]
    a1 = last - z[:, -2:-1]
    a4 = (last - z[:, -5:-4]) / 4
    phase = (last - z.mean(1, keepdim=True)) / scale[..., None]
    info = (fx - last) / scale[..., None]
    norm = rms(difference).clamp_min(3e-7)
    u = difference / norm[..., None]
    direction = dot(u, a4 / rms(a4).clamp_min(3e-6)[..., None])
    turn = dot(u, a1 / rms(a1).clamp_min(3e-6)[..., None])
    progress = fx.new_tensor([.25, .50, .75, 1.])[None, :, None, None].expand_as(direction)
    three = (
        ((rms(a4) / scale).log1p()).expand_as(direction),
        rms(phase).log1p().expand_as(direction),
        ((scale.log() + 5) / 4).expand_as(direction).clamp(-3, 3),
    )
    fields = (*three, rms(info).log1p(), (norm / scale).log1p(), direction, turn, progress,
              torch.full_like(direction, 1.0 if neural else 0.0))
    key = torch.stack(fields, -1)
    assert key.shape[-1] == NKEY
    return key, u * (norm > 3e-7)[..., None]


def sufficient(x, cut, support):
    """Use the prefix for both forecast streams and the next four observed labels for the response."""
    if x.shape[2] < cut + HORIZON:
        raise ValueError("Observed window does not contain the complete hindcast")
    prefix = x[:, :, :cut].contiguous()
    fx, variants = support.forecasts(prefix)
    anchor = tiles(fx)
    scale = prefix_units(prefix)[:, None]
    response = components(normalized(tiles(x[:, :, cut:cut + HORIZON]) - anchor, scale))
    shuffled_response = response.roll(shifts=(1, 2), dims=(2, 3))
    keys, grams, signed, displaced = [], [], [], []
    for k in range(variants.shape[2]):
        field = tiles(variants[:, :, k])
        key, direction = descriptor(prefix, anchor, field - anchor, scale, neural=k == 0)
        coef = components(direction)
        xt = coef.transpose(-2, -1)
        keys.append(key)
        grams.append(coef @ xt / 64)
        signed.append(response @ xt / 64)
        displaced.append(shuffled_response @ xt / 64)
    return dict(zip(PACKETS, map(lambda t: torch.cat(t, 1), (keys, grams, signed, displaced))))


def observed_stats(x, support):
    if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64):
        raise ValueError("The response requires [N,2,20,32,64] physical velocity")
    windows = [sufficient(x, c, support) for c in EPISODES]
    return {k: torch.cat([w[k] for w in windows], 1) for k in PACKETS}


def cache_identity(role):
    paths = (Path(__file__).resolve(), CAD / f"{role}_identity.json", CAD / "pair_lineage.json",
             SCOPE / "support_match" / "evidence.py", SCOPE / "history_state" / "history.pt",
             SCOPE / "history_state" / "transition.py", SCOPE / "shadow_operator" / "shadow_data.py",
             SCOPE.parent / "combination" / "multi" / "combine_fforma6.json", ANCHOR)
    return {str(f.relative_to(SCOPE.parent)): file_hash(f) for f in paths}


@torch.inference_mode()
def prepare_episode(role):
    CACHE.mkdir(exist_ok=True, parents=True)
    ident = cache_identity(role)
    version = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    p = CACHE / f"{role}_{version}.pt"
    if p.exists():
        r = torch.load(p, map_location="cpu")
        assert r["identity"] == ident
        return r

    support = Support()
    raw = prepare(role)
    ix = subsets(raw, role)
    collect = {k: [] for k in PACKETS}
    for start in range(0, len(ix), 12):
        ids = ix[start:start + 12]
        x = raw["x"][ids].cuda().float()
        row = observed_stats(x, support)
        for name, f in row.items():
            assert torch.isfinite(f).all(), (role, name)
            collect[name].append(f.cpu())
    pack = dict(identity=ident, meta=[raw["meta"][j] for j in ix],
                **{k: torch.cat(v) for k, v in collect.items()})
    temp = p.with_suffix(".part")
    torch.save(pack, temp)
    temp.replace(p)
    rec = dict(role=role, windows=len(ix), cache=p.name, sha=file_hash(p), dependencies=ident,
               sample_cutoffs=list(EPISODES), known_future_observed_per_cut=HORIZON,
               new_native_evaluations=0)
    (HERE / f"{role}_identity.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(role, len(ix), flush=True)
    return pack


def load_episode(role):
    query = centered(role)
    support = prepare_episode(role)
    assert query["meta"] == support["meta"]
    return {**query, **{k: support[k] for k in PACKETS}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles", nargs="+", choices=FIT + VALID)
    a = p.parse_args()
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    for role in a.roles:
        prepare_episode(role)
