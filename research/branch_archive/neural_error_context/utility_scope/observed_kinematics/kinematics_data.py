"""Input-only kinematic features and a separately assembled physical-risk target."""
import hashlib
import json
import os
from pathlib import Path

import torch

from direction_data import BASES, CAD, FIT, VALID, basis_from, by_ref, device, dot, normalize, physical, prepare, project, rms, subsets, tiles
from strong_center import ANCHOR, cache_path as center_file

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DIPRED_KINEMATICS_CACHE", "/tmp/dipred-observed-kinematics"))
EPS = 3e-7


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def grad(velocity):
    dy, dx = torch.gradient(velocity, dim=(-2, -1))
    return tiles(dx), tiles(dy)


def rms_time(field):
    return field.square().mean((1, 4)).sqrt()


def local_fit(x):
    """Fit dx/dframe and dy/dframe by the two-component transport equation."""
    dx, dy = grad((x[:, :, 1:] + x[:, :, :-1]) * .5)
    dt = tiles(x.diff(dim=2))
    mean = lambda a: a.mean((1, 4))
    xx, yy, xy = mean(dx.square()), mean(dy.square()), mean(dx * dy)
    rx, ry = -mean(dt * dx), -mean(dt * dy)
    strength = xx + yy
    ridge = .02 * strength + 1e-10
    xxr, yyr = xx + ridge, yy + ridge
    det = (xxr * yyr - xy.square()).clamp_min(1e-20)
    ax = (yyr * rx - xy * ry) / det
    ay = (xxr * ry - xy * rx) / det
    condition = ((xx * yy - xy.square()) / (strength.square() + 1e-20)).clamp(0, .25) * 4
    confidence = condition * strength / (strength + 1e-10)
    return torch.stack((ax, ay), -1).clamp(-3, 3), confidence, (dt, dx, dy)


def transport(a, dx, dy):
    return -(a[:, None, :, :, 0, None] * dx + a[:, None, :, :, 1, None] * dy)


def observed(x):
    hist = tiles(x)
    past = hist[:, -1:] - hist[:, -2:-1]
    mid = (hist[:, -1:] - hist[:, -5:-4]) / 4
    early = (hist[:, -5:-4] - hist[:, -9:-8]) / 4
    spread = rms_time(hist[:, -10:] - hist[:, -10:].mean(1, keepdim=True))
    activity = rms_time(hist[:, -10:].diff(dim=1))
    scale = torch.maximum(torch.maximum(activity, .20 * spread),
                          .025 * activity.square().mean((1, 2), keepdim=True).sqrt()).clamp_min(3e-6)
    a1, cond1, _ = local_fit(x[:, :, :10])
    a2, cond2, (dt, dx, dy) = local_fit(x[:, :, 10:])
    predicted = transport(a1, dx, dy)
    late_fit = transport(a2, dx, dy)
    late_complexity = rms_time(dt)
    curl = dx[..., 64:] - dy[..., :64]
    div = dx[..., :64] + dy[..., 64:]
    curl_rms = curl.square().mean((1, 4)).sqrt()
    div_rms = div.square().mean((1, 4)).sqrt()
    gradient_rms = (rms_time(dx).square() + rms_time(dy).square()).sqrt()
    speed = a1.square().sum(-1).sqrt()
    observational_length = spread / gradient_rms.clamp_min(EPS)
    support_residual = rms_time(dt - predicted)
    features = (a1[..., 0].asinh(), a1[..., 1].asinh(), a2[..., 0].asinh(), a2[..., 1].asinh(),
                cond1, cond2, (a1 - a2).norm(dim=-1).log1p(),
                (speed / observational_length.clamp_min(.25)).log1p(),
                (support_residual / late_complexity.clamp_min(EPS)).clamp(0, 6),
                (rms_time(dt - late_fit) / late_complexity.clamp_min(EPS)).clamp(0, 6),
                (curl_rms / gradient_rms.clamp_min(EPS)).asinh(),
                (div_rms / gradient_rms.clamp_min(EPS)).asinh(),
                (gradient_rms / scale).asinh(), (curl_rms / scale).asinh())
    lawful = torch.stack(features, -1)
    dlast = transport(a1, *grad(x[:, :, -1:]))
    expected = transport(a2, *grad(x[:, :, -1:]))
    evidence = torch.stack((scale.log(), (spread / scale).log1p(), (activity / scale).log1p(),
                            (rms(mid)[:, 0] / scale).log1p(),
                            dot(normalize(mid), normalize(early))[:, 0]), -1)
    return lawful, evidence, scale, (past, mid, early, dlast, expected)


def issue_features(x, center, references, history=False):
    """No withheld label, file ID, dt, condition or cohort reaches the probe."""
    local, persistence, scale, motions = observed(x)
    past, middle, early, tx1, tx2 = motions
    history_refs = {k: references[k] for k in BASES}
    floors = basis_from(center, history_refs)
    original = past.expand_as(center) if history else tiles(references["native"]) - center
    innovation = project(project(original, floors), floors)
    energy = rms(innovation)
    active = energy > torch.maximum(rms(original) * 2e-4, energy.new_tensor(EPS))
    direction = normalize(innovation) * active[..., None]
    phase = center - tiles(x[:, :, -1:])
    inc = torch.cat((phase[:, :1], phase.diff(dim=1)), 1)
    scale_t = scale[:, None]
    lead = torch.linspace(.05, 1, 20, device=x.device)[None, :, None, None].expand_as(active)
    flow = physical(center) if history else references["native"]
    ref_slope = tiles(torch.cat((flow[:, :, :1] - x[:, :, -1:], flow.diff(dim=2)), 2))
    a = torch.sinh(local[..., :2])
    ref_transport = transport(a, *grad(flow))
    base = torch.stack((lead, lead.square(), active.float(),
                        (energy / scale_t).log1p(), (rms(original) / scale_t).log1p(),
                        (rms(phase) / scale_t).log1p(), (rms(inc) / scale_t).log1p(),
                        dot(direction, normalize(past)), dot(direction, normalize(middle)),
                        dot(direction, normalize(early)), dot(direction, normalize(inc)),
                        (rms(tiles(x[:, :, -1:])) / scale_t).log1p().expand_as(lead)), -1)
    base = torch.cat((base, persistence[:, None].expand(*base.shape[:-1], persistence.shape[-1])), -1)
    extra = torch.stack((dot(direction, normalize(tx1)), dot(direction, normalize(tx2)),
                         dot(direction, normalize(ref_transport)), dot(normalize(ref_slope), normalize(ref_transport)),
                         (rms(ref_transport) / scale_t).log1p()), -1)
    extra = torch.cat((local[:, None].expand(*extra.shape[:-1], local.shape[-1]), extra), -1)
    assert base.shape[-1] == 17 and extra.shape[-1] == 19
    summary = torch.cat((persistence, local), -1).mean((1, 2))
    return dict(base=base, extra=extra, unit=scale_t * active, direction=direction, summary=summary)


def cache_receipt(role):
    ancestor = CAD / f"{role}_identity.json"
    prior_dir = HERE.parent / "residual_state" / "strong_center_data"
    return dict(code=digest(Path(__file__)), source=digest(ancestor),
                anchor=digest(ANCHOR), center_score=digest(prior_dir / f"{role}.json"),
                projection_code=digest(HERE.parent / "signed_transfer" / "direction_data.py"),
                lineage=digest(CAD / "pair_lineage.json"), native_calls_added=0)


def extract(role):
    """Use registered frozen predictions and do not fall back to issuing raw data."""
    source = json.loads((CAD / f"{role}_identity.json").read_text())
    from cadence_data import CACHE as ISSUE_CACHE
    path = ISSUE_CACHE / source["cache"]
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = prepare(role)
    selected = subsets(saved, role)
    center = torch.load(center_file(role), map_location="cpu")
    rows = [saved["meta"][i] for i in selected]
    assert center["meta"] == rows
    return saved, selected, center["center"], rows


@torch.inference_mode()
def data(role):
    identity = cache_receipt(role)
    tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:15]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{role}_{tag}.pt"
    if path.exists():
        pack = torch.load(path, map_location="cpu")
        assert pack["receipt"] == identity
        return pack
    saved, selected, center, rows = extract(role)
    storage = {}
    for start in range(0, len(rows), 24):
        inds = selected[start:start + 24]
        x, y = [saved[k][inds].cuda().float() for k in ("x", "y")]
        center_b = center[start:start + len(x)].cuda().float()
        residual = tiles(y) - center_b
        refs = by_ref(saved["refs"][inds].cuda())
        outputs = {}
        for axis, is_history in (("native", False), ("history", True)):
            feature = issue_features(x, center_b, refs, is_history)
            target = dot(residual, feature["direction"])
            outputs.update({f"{axis}_{key}": v for key, v in feature.items()
                            if key not in ("summary", "direction")})
            outputs[f"{axis}_signed"] = target
            if role in VALID:
                outputs[f"{axis}_direction"] = feature["direction"]
        outputs.update(summary=feature["summary"], risk=residual.square().mean((1, 2, 3, 4)))
        if role in VALID:
            outputs.update(center=center_b, y=tiles(y))
        for key, value in outputs.items():
            assert torch.isfinite(value).all(), (role, key)
            # Preserve all quantities entering physical score and the subspace identity in FP32.
            if key.endswith(("_base", "_extra")):
                value = value.half()
            storage.setdefault(key, []).append(value.cpu())
    pack = dict(receipt=identity, meta=rows, **{k: torch.cat(v) for k, v in storage.items()})
    temp = path.with_suffix(".part")
    torch.save(pack, temp)
    temp.replace(path)
    print("Extracted", role, len(rows), flush=True)
    return pack


if __name__ == "__main__":
    device()
    torch.backends.cuda.matmul.allow_tf32 = False
    for role in FIT + VALID:
        data(role)
