"""Build observed-prefix context and retain the original physical sample identities."""
import hashlib
import json
import os
from pathlib import Path

import torch

from direction_data import device, prepare, subsets, tiles
from episode_data import EPISODES, HORIZON, Support, prefix_units
from kinematics_data import digest
from readout_data import FIT, VALID, cache_identity

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DIPRED_WINDOW_CALIBRATION_CACHE", "/tmp/dipred-episodic-calibration-v1"))
TOKEN_KEY = 8
TOKEN_VALUE = 11


def diff(x):
    return torch.cat((torch.zeros_like(x[:, :1]), x.diff(dim=1)), dim=1)


def corr(a, b):
    return (a*b).mean((1, 4))


def normal(x):
    size = corr(x, x).sqrt()
    return x / size[:, None, :, :, None].clamp_min(1e-6)


def error_statistics(response, first, second):
    scale = corr(response, response).sqrt()
    # Keep the chronological support leads as separate values.
    a = (response * first).mean(-1).movedim(1, -1)
    b = (response * second).mean(-1).movedim(1, -1)
    changes = corr(diff(response), second)
    second_energy = corr(diff(response), diff(response)).sqrt()
    return torch.cat((a.asinh(), b.asinh(), changes.asinh()[..., None],
                      scale.log1p()[..., None], second_energy.log1p()[..., None]), dim=-1)


@torch.no_grad()
def context_tokens(x, support):
    """Use observation only: predict four frames from each legal proper prefix."""
    if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64):
        raise ValueError("expected [batch,2,20,32,64] velocity observations")
    keys, paired, misplaced = [], [], []
    for cut in EPISODES:
        prefix = x[:, :, :cut].contiguous()
        h, variants = support.forecasts(prefix)
        anchor = tiles(h)
        u = prefix_units(prefix)
        denom = u[:, None, :, :, None]
        error = ((tiles(x[:, :, cut:cut + HORIZON]) - anchor) / denom).clamp(-12, 12)
        wrong = error.roll((1, 2), dims=(2,3))
        obs = tiles(prefix)
        last = obs[:, -1:]
        trend = ((last - obs[:, -5:-4]) / denom).clamp(-20,20)
        delta = ((last - obs.mean(1, keepdim=True)) / denom).clamp(-20,20)
        ref_motion = ((anchor - last) / denom).clamp(-20,20)
        for stream in range(variants.shape[2]):
            d = ((tiles(variants[:, :, stream]) - anchor) / denom).clamp(-15,15)
            first = normal(d)
            slope = diff(d)
            second = normal(slope - corr(slope, first)[:, None, :, :, None] * first)
            values = (u.log().clamp(-15,5) / 5, corr(trend,trend).sqrt().log1p(),
                      corr(delta,delta).sqrt().log1p(), corr(ref_motion,ref_motion).sqrt().log1p(),
                      corr(d,d).sqrt().log1p(), corr(slope,slope).sqrt().log1p(),
                      torch.full_like(u, cut/20), torch.full_like(u, float(stream)))
            keys.append(torch.stack(values, -1))
            paired.append(error_statistics(error,first,second))
            misplaced.append(error_statistics(wrong,first,second))
    output = {"key": torch.stack(keys, -2), "paired": torch.stack(paired, -2), "misplaced":torch.stack(misplaced, -2)}
    assert output["key"].shape[-1] == TOKEN_KEY and output["paired"].shape[-1] == TOKEN_VALUE
    return output


def token_identity(role):
    return dict(code=digest(Path(__file__)), source=cache_identity(role),
                cuts=EPISODES, within_prefix_leads=HORIZON, extra_native_evaluations=0)


@torch.inference_mode()
def token_cache(role):
    if role not in FIT + VALID:
        raise ValueError("role is outside the registered development source")
    CACHE.mkdir(parents=True, exist_ok=True)
    identity = token_identity(role)
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE / f"{role}_{key}.pt"
    if path.exists():
        return torch.load(path,map_location="cpu")
    raw = prepare(role)
    sel = subsets(raw,role)
    support = Support()
    storage = {}
    for lo in range(0,len(sel),12):
        x = raw["x"][sel[lo:lo+12]].cuda().float()
        for name,v in context_tokens(x,support).items():
            assert torch.isfinite(v).all(), (role,name)
            storage.setdefault(name,[]).append(v.cpu())
    payload = dict(identity=identity, meta=[raw["meta"][i] for i in sel],
                   **{k:torch.cat(v) for k,v in storage.items()})
    temporary = path.with_suffix(f".{os.getpid()}.part")
    torch.save(payload,temporary)
    temporary.replace(path)
    print(role,len(sel), flush=True)
    return payload


if __name__ == "__main__":
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    for selected_role in FIT + VALID:
        token_cache(selected_role)
