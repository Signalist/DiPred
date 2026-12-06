"""Assemble short observed hindcast errors and the next legal DiPred action."""

from pathlib import Path

import torch

from direction_data import CAD, by_ref, prepare, subsets, tiles
from episode_data import EPISODES, HORIZON, Support, cache_identity
from history_basis import HISTORY_LIBRARY, geometry
from kinematics_data import digest
from learn_action import third_axis, tokens
from strong_center import ANCHOR, cache_path, centered

HERE = Path(__file__).resolve().parent
CENTRES = ("strong_H", "ordinary_logit")
MODES = ("motion", "magnitude", "displaced", "signed")


def response(obs, support):
    errors, motions = [], []
    for cut in EPISODES:
        prefix = obs[:, :, :cut].contiguous()
        forecast, _ = support.forecasts(prefix)
        future_observed = obs[:, :, cut:cut + HORIZON]
        errors.append(tiles(future_observed - forecast))
        motions.append(tiles(future_observed - obs[:, :, cut - 1:cut + HORIZON - 1]))
    return torch.cat(errors, 1), torch.cat(motions, 1)


def action_features(obs, c, h, library, scale, native, error, motion):
    u, v, active = geometry(c, h, library)
    d, good = third_axis(c, h, library, (u, v), native)
    d = d * (active & good)
    unit = scale[:, None].clamp_min(3e-6)
    current = tokens(obs, c, h, library, (u, v, d), scale, native)

    def project(sequence):
        value = torch.einsum("bsyxv,btyxv->btyxs", sequence, d) / d.shape[-1]
        return (value / unit[..., None]).asinh()

    e = project(error)
    e_size = (error.square().mean(-1).sqrt().movedim(1, -1)[:, None] / unit[..., None]).log1p()
    m_size = (motion.square().mean(-1).sqrt().movedim(1, -1)[:, None] / unit[..., None]).log1p()
    common = {"motion": m_size, "magnitude": e_size, "displaced": e_size, "signed": e_size}
    features = {"motion": project(motion), "magnitude": e.abs(),
                "displaced": project(error.roll((1, 2), dims=(2, 3))), "signed": e}
    out = {arm: torch.cat((current, common[arm].expand_as(f), f), -1) for arm, f in features.items()}
    return d, out


def role_identity(role):
    return dict(issue=digest(CAD / f"{role}_identity.json"), strong_H=digest(cache_path(role)),
                H_checkpoint=digest(ANCHOR), observed_support=cache_identity(role),
                code=digest(Path(__file__)), new_native_issues=0)


@torch.inference_mode()
def samples(role, support, stride=16):
    raw = prepare(role)
    allowed = subsets(raw, role)
    h_store = centered(role)
    assert [raw["meta"][i] for i in allowed] == h_store["meta"]
    for j in range(0, len(allowed), stride):
        ix = allowed[j:j + stride]
        obs = raw["x"][ix].cuda().float().contiguous()
        truth = raw["y"][ix].cuda().float()
        refs = by_ref(raw["refs"][ix])
        library = {name: tiles(refs[name].cuda()) for name in HISTORY_LIBRARY}
        q = refs["native"].cuda()
        h = h_store["h"][j:j + len(ix)].cuda()
        scale = h_store["unit"][j:j + len(ix), 0].cuda()
        e, m = response(obs, support)
        bases = (h, tiles(refs["ordinary_logit"].cuda()))
        data = {name: (centre, *action_features(obs, centre, h, library, scale, q, e, m))
                for name, centre in zip(CENTRES, bases)}
        yield h_store["meta"][j:j + len(ix)], truth, scale, data
