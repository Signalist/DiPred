"""Matched recurrent and parallel fits using frozen velocity predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import METRICS, REFERENCES, banks, fixed_scales, set_device
from kinematics_data import digest
from local_frame import ARMS, forward, prepare
from measured_attention import ID, StateReadout, batches, choose
from physical_metrics import rows
from projected_phase import short_issues
from revision_data import load_roles
from revision_refs import compare_simple

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screen"
BASE = "simple_refit"
STEPS = (360, 720)
LABELS = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", ordinary_logit="Ordinary combination",
              fixed_signed="Fixed coordinates", flow_signed="Mean-flow coordinates", strain_signed="Strain coordinates",
              misplaced_strain="Spatially mismatched", strain_motion="Matched observed motion",
              strain_history_query="History query", strain_parallel="Matched parallel")


def fit(root, arm, seed, view, bank, scale, draws):
    axis, features = view
    torch.manual_seed(seed)
    model = StateReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    stats, weights = [], {}
    for step, selected in enumerate(draws, 1):
        d, state, _ = forward(model, arm, axis[selected], tuple(v[selected] for v in features))
        center = bank[BASE][selected]
        if step == 1:
            assert torch.equal(center+d, center)
        error = (center + d - bank["y"][selected]).square().mean((1, 3, 4))
        loss = error.mean() / scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        support_grad = model.key.weight.grad.norm()
        state_grad = model.state.weight_hh.grad.norm()
        if step == 3:
            assert min(float(support_grad), float(state_grad)) > 0
        opt.step()
        with torch.no_grad():
            vals = torch.stack((loss, error.mean(), error[:, 0].mean(), error[:, :5].mean(), error[:, -5:].mean(),
                                d.square().mean(), state.var(dim=1).mean(), norms, support_grad, state_grad)).cpu().tolist()
        assert np.isfinite(vals).all()
        stats.append((step, *vals))
        if step in STEPS:
            path = root / f"{arm}_{step}.pt"
            torch.save(model.state_dict(), path)
            weights[str(step)] = digest(path)
            print(arm, step, "training physical MSE", vals[1], flush=True)
    labels = ("step", "loss", "mse", "first", "early5", "late5", "energy", "state_var", "grad", "support_grad", "state_grad")
    pd.DataFrame(stats, columns=labels).to_csv(root / f"{arm}_training.csv", index=False)
    return dict(weights=weights, parameters=sum(p.numel() for p in model.parameters()), initial_zero=True,
                step3_support_grad=stats[2][-2], step3_state_grad=stats[2][-1])


def restore(root, arm, step, info):
    path = root / f"{arm}_{step}.pt"
    assert digest(path) == info["weights"][str(step)]
    model = StateReadout().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def score(root, bank, meta, weights, with_releases):
    values = []
    metadata = meta[[*ID, "shift"]].to_dict("records")
    center, target = bank[BASE], bank["y"]
    references = (*REFERENCES, "linear", "strong_direct", "ordinary_ridge") if with_releases else REFERENCES
    for arm in references:
        r = rows(metadata, arm, bank[arm], target, center)
        for step in STEPS:
            values.extend(dict(z, checkpoint=step) for z in r)
    for arm, (axis, features) in prepare(bank, weights):
        for step in STEPS:
            model = restore(root, arm, step, weights[arm])
            pieces = []
            for a in range(0, len(meta), 12):
                ix = slice(a, a+12)
                pieces.append(forward(model, arm, axis[ix], tuple(v[ix] for v in features))[0])
            result = torch.cat(pieces) + center
            values.extend(dict(z, checkpoint=step) for z in rows(metadata, arm, result, target, center))
    return pd.DataFrame(values)


def report(root, raw):
    assert not raw.duplicated([*ID, "shift", "checkpoint", "arm", "lead"]).any()
    assert raw.groupby([*ID, "shift", "checkpoint", "arm"]).lead.nunique().eq(20).all()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    t = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    columns = ["panel", "stratum", "checkpoint", "role", "domain", "file", "rate", "arm"]
    perfile = t.groupby(columns)[list(METRICS)].mean().reset_index()
    perfile.to_csv(root / "physical_files.csv", index=False)
    comparisons = []
    for key, part in perfile.groupby(columns[:3]):
        arms = [name for name in ("strain_signed", "flow_signed", "fixed_signed") if name in set(part.arm)]
        for arm in arms:
            for ref in sorted(set(part.arm) - {arm}):
                pair = part[part.arm.isin((arm, ref))]
                for metric in METRICS[:8]:
                    stats = paired(pair, metric, "arm", arm, ref)
                    comparisons.append(dict(zip(columns[:3], key), arm=arm, reference=ref, metric=metric, **stats))
    pd.DataFrame(comparisons).to_csv(root / "paired.csv", index=False)
    curves = t.groupby([*columns, "lead"]).mse.mean().groupby(level=[*columns[:3], "arm", "lead"]).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    for (panel, stratum), g in curves[curves.checkpoint.eq(STEPS[-1])].groupby(columns[:2]):
        m = g.pivot(index="lead", columns="arm", values="mse")
        assert m.index.tolist() == list(range(1, 21))
        render(m, {k: LABELS[k] for k in LABELS.keys() & set(m.columns)}, root / f"{panel}_{stratum}")


def main(seed, arms):
    set_device()
    root = SCREEN / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    packs, index, registered = banks()
    train, fit_index = choose(packs, index, "fit")
    valid, validate_index = choose(packs, index, "development")
    staggered, staggered_index, archive = load_roles(("source_selection",),
                                                     ["x", "y", *REFERENCES, "linear", "strong_direct", "ordinary_ridge"])
    compare_simple(staggered)
    staggered["support"] = short_issues(staggered["x"], Support())
    staggered_index = staggered_index.assign(panel="staggered", stratum="all")
    assert set(validate_index.file) == set(staggered_index.file)
    assert set(fit_index.file).isdisjoint(staggered_index.file)
    draw = batches(fit_index, seed, STEPS[-1])
    scale = fixed_scales(train, fit_index)["source"]
    assert all(fit_index.file.iloc[ix].is_unique for ix in draw)
    sample = {k: v[:3] for k, v in train.items()}
    x1 = dict(prepare(sample, ("strain_signed",)))["strain_signed"]
    x2 = dict(prepare(dict(sample, y=sample["y"].flip(0) + 123.), ("strain_signed",)))["strain_signed"]
    assert torch.equal(x1[0], x2[0]) and all(torch.equal(u, v) for u, v in zip(x1[1], x2[1]))
    model_info = {}
    for arm, views in prepare(train, arms):
        model_info[arm] = fit(root, arm, seed, views, train, scale, draw)
    raw = pd.concat((score(root, valid, validate_index.assign(shift=-1), model_info, False),
                     score(root, staggered, staggered_index, model_info, True)), ignore_index=True)
    report(root, raw)
    lock = dict(code=digest(Path(__file__)), representation=digest(HERE / "local_frame.py"),
                registered=registered, staggered_archive=archive, weights=model_info, seed=seed,
                training_original_files=fit_index.file.nunique(), training_windows=len(fit_index),
                held_original_files=validate_index.file.nunique(), held_registered_windows=len(validate_index),
                held_staggered_windows=len(staggered_index), steps=list(STEPS), training_scale=scale,
                training_draws=hashlib.sha256(np.stack(draw).tobytes()).hexdigest(), complete_physical_leads=len(raw),
                samples_per_arm=sum(map(len, draw)), future_replacement_invariant=True, native_followup_calls=0,
                independent_confirmation_opened=0)
    (root / "receipt.json").write_text(json.dumps(lock, indent=2)+"\n")
    print("Scored", len(raw), "physical future errors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=tuple(ARMS))
    args = parser.parse_args()
    main(args.seed, args.arms)
