"""Train a matched learned third-axis correction with or without native geometry."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from coverage_splits import designs
from direction_data import by_ref, prepare, subsets, tiles
from fit_calibrator import coverage_weights
from fit_probe import SampleWindows, relative_energy
from history_basis import HERE, HISTORY_LIBRARY, XOnlyCenter, lead_query, native_defaults, prepare_pair, source_identity
from kinematics_data import device, digest
from lead_model import LeadState
from phase_data import tangent
from readout_data import FIT, VALID
from score_directions import projected


ARMS = ("history3", "history3_query", "native3")
SCOPES = ("all", "high_near", "high_blocked")


class ActionHead(LeadState):
    def __init__(self, context_size, local_size):
        super().__init__(context_size, local_size)
        self.decode = nn.Linear(2 * self.width, 3)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)


def third_axis(c, h, library, axes, native=None):
    basis = []
    for v in [h - c] + [library[k] - c for k in HISTORY_LIBRARY]:
        q, _ = projected(v, basis)
        basis.append(q)
    if native is None:
        x, y = tangent(c)
        direction = tangent(x)[0] + tangent(y)[1]
    else:
        direction = tiles(native) - c
    axis, active = projected(direction, basis + list(axes))
    return axis, active


def tokens(x, c, h, library, axes, scale, native=None):
    local = lead_query(x, c, h, library, axes[:2], scale, native)
    measured = tiles(x)
    last = measured[:, -1:]
    query = library["older_H"] if native is None else tiles(native)
    delta_q = query - torch.cat((last, query[:, :-1]), 1)
    delta_c = c - torch.cat((last, c[:, :-1]), 1)
    positions = (query - c, c - h, delta_q, delta_c, measured[:, -1:] - measured[:, -5:-4])
    signed = torch.stack([((p * axes[2]).mean(-1) / scale[:, None].clamp_min(3e-6)).asinh()
                          for p in positions], -1)
    return torch.cat((local, signed), -1)


def fields(role, history):
    raw = prepare(role)
    ids = subsets(raw, role)
    off = 0
    for meta, x, c, y, h, library, scale, axes, active, context, _, _ in prepare_pair(role, history):
        stop = off + len(meta)
        k = ids[off:stop]
        assert [raw["meta"][i] for i in k] == meta
        issued = by_ref(raw["refs"][k])["native"].cuda()
        old, _ = third_axis(c, h, library, axes)
        native, _ = third_axis(c, h, library, axes, issued)
        hs = (*axes, old * active)
        nd = (*axes, native * active)
        leads = {
            "history3": (hs, tokens(x, c, h, library, hs, scale)),
            "history3_query": (hs, tokens(x, c, h, library, hs, scale, issued)),
            "native3": (nd, tokens(x, c, h, library, nd, scale, issued)),
        }
        yield meta, c, y, scale, context, leads
        off = stop
    assert off == len(ids)


def identity(role):
    return dict(ancestor=source_identity(role), feature_code=digest(Path(__file__)), native_calls=0)


@torch.inference_mode()
def cache(role, history):
    depot = Path(os.getenv("DIPRED_ACTION_CACHE", "/tmp/dipred-history-action"))
    depot.mkdir(parents=True, exist_ok=True)
    note = identity(role)
    key = hashlib.sha256(json.dumps(note, sort_keys=True).encode()).hexdigest()[:16]
    path = depot / f"{role}_{key}.pt"
    if path.is_file():
        saved = torch.load(path, map_location="cpu")
        assert saved["identity"] == note
        return saved
    rows, store = [], {}
    for meta, c, y, scale, context, basis in fields(role, history):
        rows.extend(meta)
        r = y - c
        batch = dict(context=context, scale=scale, risk=r.square().mean((2, 3, 4)))
        for arm, (dirs, local) in basis.items():
            g = torch.stack(dirs, -1)
            batch[arm + "_local"] = local
            batch[arm + "_gram"] = g.transpose(-1, -2) @ g / g.shape[-2]
            batch[arm + "_target"] = (g * r[..., None]).mean(-2)
        for key, v in batch.items():
            assert v.isfinite().all()
            store.setdefault(key, []).append(v.cpu())
    result = dict(meta=rows, identity=note, **{k: torch.cat(v) for k, v in store.items()})
    tmp = path.with_suffix(".tmp")
    torch.save(result, tmp)
    tmp.replace(path)
    print("cached action", role, len(rows), flush=True)
    return result


def data(roles, h):
    a = [cache(r, h) for r in roles]
    keys = set(a[0]) - {"meta", "identity"}
    pack = {k: torch.cat([v[k] for v in a]).cuda() for k in keys}
    df = pd.DataFrame([x for v in a for x in v["meta"]]).assign(prior=pack["risk"].mean(1).cpu().numpy())
    return pack, df, {r: p["identity"] for r, p in zip(roles, a)}


def excess(net, pack, idx, arm):
    coef, hidden = net(pack["context"][idx], pack[arm + "_local"][idx], pack["scale"][idx], 0)
    en = (coef[..., None, :] @ pack[arm + "_gram"][idx] @ coef[..., None]).flatten(-2).mean((2, 3, 4))
    dot = (pack[arm + "_target"][idx] * coef).sum(-1).mean((2, 3))
    return en - 2 * dot, en, coef, hidden


@torch.no_grad()
def validate(net, val, frame, ix, arm):
    net.eval()
    risks = []
    for sel in np.array_split(ix, int(np.ceil(len(ix) / 36))):
        diff, *_ = excess(net, val, sel, arm)
        risks.extend((val["risk"][sel] + diff).mean(1).cpu().tolist())
    return relative_energy(risks, frame.iloc[ix])


def fit(folder, selected, train, val, arm, seed, steps):
    a, tm, ti = train
    b, vm, vi = val
    tx, vx = selected
    scale = coverage_weights(tm, tx)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{arm}.pt"
    torch.manual_seed(seed)
    dims = [a["context"].shape[-1], a[arm + "_local"].shape[-1]]
    model = ActionHead(*dims).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    sampler = SampleWindows(tm, tx, seed)
    draws = hashlib.sha256()
    best, best_step = float("inf"), 0
    rows = []
    for i in range(steps + 1):
        line = dict(step=i)
        if i % 150 == 0 or i == steps:
            value = validate(model, b, vm, vx, arm)
            line["validation"] = value
            if value < best:
                best, best_step = value, i
                torch.save(dict(dims=dims, state=model.state_dict(),
                                params=sum(p.numel() for p in model.parameters())), path)
        if i < steps:
            model.train()
            ids = sampler.draw()
            draws.update(ids.tobytes())
            e, energy, z, hidden = excess(model, a, ids, arm)
            loss = (e.mean(1) / scale[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            opt.step()
            with torch.no_grad():
                risk = a["risk"][ids] + e
                line.update(loss=float(loss), correction_energy=float(energy.mean()),
                            first=float(risk[:, 0].mean()), early=float(risk[:, :5].mean()),
                            late=float(risk[:, -5:].mean()), mse=float(risk.mean()),
                            gradient=float(gradient), state_variance=float(hidden.var(-1).mean()),
                            coefficient=float(z.square().mean().sqrt()),
                            third_coefficient=float(z[..., -1].square().mean().sqrt()),
                            transition_gradient=float(model.update.weight.grad.norm()))
        rows.append(line)
    assert rows[0]["coefficient"] == 0 and max(r["transition_gradient"] for r in rows[1:6]) > 0
    pd.DataFrame(rows).to_csv(folder / f"{arm}_training.csv", index=False)
    path.with_suffix(".json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), weight=digest(path), fit=ti, validation=vi, seed=seed,
        step=best_step, total_updates=steps, value=best, windows=len(tx), selection=len(vx),
        sampled_indices_sha=draws.hexdigest(), native_evaluations_in_training=0,
    ), indent=2) + "\n")
    print("finished", folder.name, arm, best_step, round(best, 7), flush=True)


def run(root, scopes, seeds, arms, steps):
    device()
    native_defaults()
    history = XOnlyCenter()
    a, b = data(FIT, history), data(VALID, history)
    s = designs(a[1], b[1])
    masks = {"all": (np.arange(len(a[1])), np.arange(len(b[1]))),
             "high_near": s[3, "near"][:2], "high_blocked": s[3, "blocked"][:2]}
    for scope in scopes:
        for seed in seeds:
            for arm in arms:
                fit(root / f"{scope}_{seed}", masks[scope], a, b, arm, seed, steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "learned_action")
    p.add_argument("--scopes", nargs="+", choices=SCOPES, default=SCOPES)
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--steps", type=int, default=900)
    args = p.parse_args()
    run(args.output, args.scopes, args.seeds, args.arms, args.steps)
