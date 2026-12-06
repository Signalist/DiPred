"""Matched correction inputs built on a centre issued from observation alone."""

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from cadence_data import AMP
from clock_data import moments, motion_rate
from direction_data import CAD, by_ref, features_from, physical, prepare, subsets, tiles
from episode_data import cache_identity as episode_identity, prepare_episode
from issue_state import StateIssue
from kinematics_data import digest, observed
from lead_data import local_tokens
from phase_data import tangent
from score_directions import STATE, dot, norm, projected
from strong_center import ANCHOR


HERE = Path(__file__).resolve().parent
HISTORY_STATE = STATE / "history_carry_42_1800.pt"
HISTORY_LIBRARY = ("older_H", "fforma6", "empirical", "persistence", "past_mean")
ARMS = ("history_query", "native_query", "legacy_masked")


def native_defaults():
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


class XOnlyCenter:
    def __init__(self):
        self.issue = StateIssue(HISTORY_STATE)
        assert self.issue.native is None and self.issue.d == 1

    def __call__(self, x):
        support, refs, args = self.issue.pure_history_context(x)
        with torch.autocast(device_type="cuda", dtype=AMP):
            h = tiles(self.issue.extra_center(*args))
        condition = features_from(x, support.float(), refs)
        inputs = [condition[k][:, 1].half().float() for k in ("mag", "odd", "u")]
        c = h + self.issue.net(*inputs, condition["unit"])
        library = {k: tiles(refs[k]) for k in HISTORY_LIBRARY}
        return c, h, library, condition["unit"][:, 0]


def geometry(center, h, library):
    base = []
    for vec in [h - center] + [library[k] - center for k in HISTORY_LIBRARY]:
        a, _ = projected(vec, base)
        base.append(a)
    tx, ty = tangent(center)
    u, use_u = projected(tx, base)
    v, use_v = projected(ty, base + [u])
    count = use_u & use_v
    return u * count, v * count, count


def array_cross(cross, n):
    return cross.reshape(n, 6, 4, 4, 8, 4).mean(2).movedim(1, 3).reshape(n, 4, 8, 24)


def static_context(obs, c, h, library, cross, axes, unit):
    small, persistence, _, _ = observed(obs)
    x = tiles(obs)
    fields = (x[:, -1:] - x[:, -2:-1], x[:, -1:] - x[:, -5:-4],
              x[:, -5:-4] - x[:, -9:-8], h - c, c - x[:, -1:],
              library["older_H"] - h, library["empirical"] - h)
    axes = (*axes, *(d / norm(d).clamp_min(2e-7) for d in (fields[1], fields[3], fields[4])))
    products = [dot(a, d)[:, 0, ..., 0] / norm(d)[:, 0, ..., 0].clamp_min(2e-7)
                for a in axes for d in fields]
    strengths = [(norm(d)[:, 0, ..., 0] / unit.clamp_min(3e-6)).log1p() for d in fields]
    features = torch.stack((*products, *strengths, motion_rate(x).log()), -1)
    return F.pad(torch.cat((small, persistence, cross, features), -1), (0, 4))


def lead_query(obs, center, h, library, axes, unit, issued=None):
    candidate = library["older_H"] if issued is None else tiles(issued)
    return local_tokens(obs, center, h, candidate, axes, unit)[0]


def source_identity(role):
    return dict(role=role, issue=digest(CAD / f"{role}_identity.json"),
                allowed_support=episode_identity(role),
                history_anchor=digest(ANCHOR), history_state=digest(HISTORY_STATE),
                cut_code=digest(Path(__file__)), new_native_evaluations=0,
                native_query_source="registered_native_issue",
                history_query_source="independent_history_forecast")


@torch.inference_mode()
def prepare_pair(role, history):
    raw = prepare(role)
    ids = subsets(raw, role)
    support = prepare_episode(role)
    assert [raw["meta"][i] for i in ids] == support["meta"]
    for start in range(0, len(ids), 16):
        j = slice(start, start + 16)
        use = ids[j]
        obs = raw["x"][use].cuda().float().contiguous()
        ct, h, libs, scale = history(obs)
        u, v, valid = geometry(ct, h, libs)
        cross = array_cross(support["cross"][j].cuda(), len(use))
        context = static_context(obs, ct, h, libs, cross, (u, v), scale)
        reference = by_ref(raw["refs"][use])["native"].cuda()
        native_query = lead_query(obs, ct, h, libs, (u, v), scale, reference)
        history_query = lead_query(obs, ct, h, libs, (u, v), scale)
        y = tiles(raw["y"][use].cuda())
        yield support["meta"][j], obs, ct, y, h, libs, scale, (u, v), valid, context, native_query, history_query


@torch.inference_mode()
def cached(role, history):
    work = Path(os.getenv("DIPRED_TRUE_HISTORY_CACHE", "/tmp/dipred-true-history-control"))
    work.mkdir(parents=True, exist_ok=True)
    note = source_identity(role)
    token = hashlib.sha256(json.dumps(note, sort_keys=True).encode()).hexdigest()[:16]
    target = work / f"{role}_{token}.pt"
    if target.exists():
        saved = torch.load(target, map_location="cpu")
        assert saved["identity"] == note
        return saved
    metadata, storage = [], {}
    for meta, _, c, y, _, _, scale, axes, active, context, with_q, from_h in prepare_pair(role, history):
        residual = y - c
        projections, gram = moments(residual, axes)
        chunk = dict(full=context, pure=context, local=with_q, only=from_h, scale=scale,
                     target=projections, gram=gram, risk=residual.square().mean((2, 3, 4)),
                     active=active[:, 0, ..., 0].float().mean((1, 2)))
        metadata.extend(meta)
        for k, v in chunk.items():
            assert v.isfinite().all(), (k, role)
            storage.setdefault(k, []).append(v.cpu())
    out = dict(meta=metadata, identity=note, **{k: torch.cat(v) for k, v in storage.items()})
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    torch.save(out, tmp)
    tmp.replace(target)
    print("cached history basis", role, len(metadata), flush=True)
    return out
