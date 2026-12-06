"""From one archived DiPred issue to normalized local correlations."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

import archive_replay
import stage_data
from direction_data import by_ref, prepare, subsets, tiles
from history_basis import XOnlyCenter, geometry, prepare_pair, source_identity
from kinematics_data import digest, physical
from learn_action import third_axis, tokens
from score_directions import IDS
from state_data import digest as tensor_hash


HERE = Path(__file__).resolve().parent
STAGES = HERE.parent / "stage_field"
MODES = ("final", "frame", "joint", "mismatched")
CENTRES = ("strong_state_history", "ordinary_logit")


def cue_vectors(field):
    n, t, channels, h, w = field.shape
    assert (channels, h, w) == (2, 16, 32)
    return field.reshape(n, t, 2, 4, 4, 8, 4).permute(0, 1, 3, 5, 2, 4, 6).flatten(-3)


def stage_vectors(packet):
    y = packet.float().sinh()
    early, late, last = y.unbind(2)
    fields = (late[:, :, :2] - early[:, :, :2], last[:, :, :2] - late[:, :, :2],
              late[:, :, 4:] - early[:, :, 4:], last[:, :, 4:] - late[:, :, 4:])
    return torch.stack([cue_vectors(f) for f in fields], -2)


def point_vectors(obs, centre, history, q, unit):
    origin = tiles(obs[:, :, -1:])
    fields = (tiles(q) - centre, tiles(q) - origin, history - centre, centre - origin)
    physical_fields = [physical(v / unit[:, None, ..., None]) for v in fields]
    pooled = [F.avg_pool3d(a, (1, 2, 2)).transpose(1, 2) for a in physical_fields]
    return torch.stack([cue_vectors(v) for v in pooled], -2)


def same_frame(unit):
    """Independent patch splits at the same lead occupy the same slots as temporal pairs."""
    patch = unit.unflatten(-1, (2, 4, 4))
    top, bottom = patch[..., :2, :].flatten(-3), patch[..., 2:, :].flatten(-3)
    left, right = patch[..., :2].flatten(-3), patch[..., 2:].flatten(-3)

    def gram(a, b):
        a = F.normalize(a, dim=-1, eps=1e-7)
        b = F.normalize(b, dim=-1, eps=1e-7)
        return (a @ b.transpose(-1, -2)).flatten(-2)

    return torch.cat((gram(top, bottom), gram(left, right)), -1)


def cross_frame(unit):
    values = []
    for lag in (1, 4):
        correlations = (unit[:, lag:] @ unit[:, :-lag].transpose(-1, -2)).flatten(-2)
        values.append(torch.cat((torch.zeros_like(unit[:, :lag, ..., 0, 0])[..., None].expand(
            *unit[:, :lag, ..., 0, 0].shape, 16), correlations), 1))
    return torch.cat(values, -1)


def split_cues(vectors):
    directions = F.normalize(vectors, dim=-1, eps=1e-7)
    raw = directions @ directions.transpose(-1, -2)
    active = torch.triu_indices(4, 4, offset=1, device=vectors.device)
    norms = vectors.square().mean(-1).sqrt().log1p()
    independent = torch.cat((norms, raw[..., active[0], active[1]]), -1)
    return independent, same_frame(directions), cross_frame(directions)


def mismatch(value):
    n, _, h, w, c = value.shape
    tail = value[:, 4:].reshape(n, 4, 4, h, w, c).roll(1, dims=2).reshape(n, 16, h, w, c)
    return torch.cat((value[:, :4], tail), 1)


def all_cues(packet, obs, centre, h, native, scale):
    common, local, joint = split_cues(stage_vectors(packet))
    final, _, final_joint = split_cues(point_vectors(obs, centre, h, native, scale))
    return {"final": torch.cat((final, final_joint), -1),
            "frame": torch.cat((common, local), -1),
            "joint": torch.cat((common, joint), -1),
            "mismatched": torch.cat((common, mismatch(joint)), -1)}


def one_cue(mode, packet, obs, centre, h, native, scale):
    return all_cues(packet, obs, centre, h, native, scale)[mode]


def stage_location(role):
    path = STAGES / f"{role}_identity.json"
    receipt = STAGES / f"{role}_stage_receipt.csv.gz"
    note = json.loads(path.read_text())
    assert note["identity"] == stage_data.locked_role(role)
    blob = stage_data.CACHE / note["cache"]
    assert blob.is_file()
    return path, receipt, blob, note


def load_stage(role, rows, x, native):
    if role in archive_replay.ROLES:
        return archive_replay.load(role, rows, x, native)
    path, receipt, blob, note = stage_location(role)
    assert digest(blob) == note["sha"]
    saved = torch.load(blob, map_location="cpu")
    assert saved["identity"] == note["identity"]
    a = pd.DataFrame(saved["meta"]).assign(role=role)
    reg = pd.read_csv(receipt, low_memory=False)
    labels = [key for key in IDS if key in reg.columns]
    assert len(a) == len(reg) == note["windows"]
    for k in labels:
        assert a[k].astype(str).tolist() == reg[k].astype(str).tolist(), (role, k)
    match = pd.DataFrame(rows)[labels].astype(str).merge(
        a[labels].astype(str).assign(index=range(len(a))), on=labels, validate="one_to_one", how="left")
    assert match["index"].notna().all()
    inds = match["index"].astype(int).to_numpy()
    tensor = saved["stage"][inds]
    assert tensor.shape[1:] == (20, 3, 6, 16, 32) and tensor.isfinite().all()
    expect = reg.iloc[inds]
    for field, col in ((x, "x_sha"), (native, "physical_native_sha"), (tensor, "stage_sha")):
        assert [tensor_hash(v) for v in field] == expect[col].tolist(), (role, col)
    return tensor


def identity(role):
    if role in archive_replay.ROLES:
        _, _, stamp = archive_replay.paths(role)
        note = json.loads(stamp.read_text())
        return dict(code=digest(Path(__file__)), observed=source_identity(role),
                    stage_record=digest(stamp), physical_issues_and_stage_packet_hashes=note["hashes"],
                    stage_cache_sha=note["archive"], offline_archive_denoises=note["offline_denoises"],
                    legal_native_calls=0)
    record, receipt, _, archived = stage_location(role)
    return dict(code=digest(Path(__file__)), observed=source_identity(role), stage_record=digest(record),
                physical_issues_and_stage_packet_hashes=digest(receipt), stage_cache_sha=archived["sha"],
                legal_native_calls=0)


def centre_features(obs, centre, h, lib, scale, native, packet, obs_context, centre_index):
    u, v, active = geometry(centre, h, lib)
    w, _ = third_axis(centre, h, lib, (u, v), native)
    axes = (u, v, w * active)
    local = tokens(obs, centre, h, lib, axes, scale, native)
    context = torch.cat((obs_context, torch.full_like(obs_context[..., :1], centre_index)), -1)
    return context, local, all_cues(packet, obs, centre, h, native, scale), axes


@torch.inference_mode()
def windows(role, history):
    raw = prepare(role)
    ids = subsets(raw, role)
    old = by_ref(raw["refs"][ids])
    xs = raw["x"][ids]
    native = old["native"]
    stage = load_stage(role, [raw["meta"][i] for i in ids], xs, native)
    position = 0
    for rows, x, c, truth, h, library, scale, _, _, context, _, _ in prepare_pair(role, history):
        index = slice(position, position + len(rows))
        q = native[index].cuda()
        packet = stage[index].cuda()
        other = tiles(old["ordinary_logit"][index].cuda())
        both = {name: (base, *centre_features(x, base, h, library, scale, q, packet, context, j))
                for j, (name, base) in enumerate(zip(CENTRES, (c, other)))}
        yield rows, truth, scale, both
        position += len(rows)
    assert position == len(ids)


@torch.inference_mode()
def cached(role, history):
    work = Path(os.getenv("DIPRED_NATIVE_JOINT_CACHE", "/tmp/dipred-native-joint-reliability"))
    info = identity(role)
    tag = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    path = work / f"{role}_{tag}.pt"
    work.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        rec = torch.load(path, map_location="cpu")
        assert rec["identity"] == info
        return rec
    storage, meta = {}, []
    for rows, y, scale, both in windows(role, history):
        meta.extend(rows)
        options = {}
        for label, (c, context, local, additions, axes) in both.items():
            target = y - c
            span = torch.stack(axes, -1)
            g = span.transpose(-1, -2) @ span / span.shape[-2]
            components = dict(context=context.half(), local=local.half(), gram=g,
                              target=(target[..., None] * span).mean(-2),
                              risk=target.square().mean((2, 3, 4)),
                              **{k: v.half() for k, v in additions.items()})
            for k, v in components.items():
                assert v.isfinite().all(), (label, k)
                options.setdefault(k, []).append(v)
        for key, values in options.items():
            storage.setdefault(key, []).append(torch.stack(values, 1).cpu())
        storage.setdefault("scale", []).append(scale.cpu())
    cache = dict(identity=info, meta=meta, **{k: torch.cat(v) for k, v in storage.items()})
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(cache, temp)
    temp.replace(path)
    print("Verified archive and packed joint", role, len(meta), flush=True)
    return cache


def load_pool(roles, history):
    packs = [cached(r, history) for r in roles]
    keys = set(packs[0]) - {"meta", "identity"}
    data = {k: torch.cat([pack[k] for pack in packs]).cuda() for k in keys}
    rows = pd.DataFrame([row for b in packs for row in b["meta"]])
    return data, rows, {r: p["identity"] for r, p in zip(roles, packs)}
