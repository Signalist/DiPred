"""Separate cross-Re agreement on within-window residuals from mean-error supervision."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .temporal_difference_attention import model_for as initial

TAG = "regime_temporal_gradients"
R = ROOT / "results"
FRAMES = 20
LEADS = 3
STEPS = 160
ARMS = ("ordered_plain", "ordered_grouped", "ordered_mixed", "simple_plain", "simple_grouped")


def dataset_plan(source, seed):
    groups = {}
    for row in source.rows:
        groups.setdefault(row["re"], []).append(row)
    rng = np.random.default_rng(seed + 9264)
    steps, manifest = [], []
    for step in range(1, STEPS+1):
        regimes = rng.choice(sorted(groups), 2, replace=False)
        burn = int(rng.integers(5))
        size = FRAMES * (1+burn+LEADS)
        batch = []
        for re in regimes:
            for i in rng.choice(len(groups[re]), 2, replace=False):
                row = groups[re][i]
                upper = source.arrays[row["file"]].shape[1] - size
                batch.append(dict(row, start=4*int(rng.integers(upper//4+1))))
        steps.append((batch, burn))
        manifest.extend(dict(step=step, slot=i, file=row["file"], condition=row["re"], start=row["start"],
                             burn=burn, leads=LEADS) for i, row in enumerate(batch))
    path = R / f"{TAG}_{seed}_source.csv"
    pd.DataFrame(manifest).to_csv(path, index=False)
    return steps, sha(path)


def projected_pair(left, right):
    interaction = left.dot(right)
    ln, rn = left.square().sum(), right.square().sum()
    correction = interaction.clamp(max=0)
    regular = (left+right)*.5
    projected = regular - .5*correction*(right/rn.clamp_min(1.e-20) + left/ln.clamp_min(1.e-20))
    projected = projected * (regular.norm() / projected.norm().clamp_min(1.e-20))
    cosine = interaction / (ln*rn).clamp_min(1.e-40).sqrt()
    return regular, projected, cosine


def loss_components(error):
    mean = error.mean(dim=3, keepdim=True)
    return mean.square().mean(), (error-mean).square().mean((0, 2, 3, 4, 5))


def gradient(loss, parameters, retain):
    values = torch.autograd.grad(loss, parameters, retain_graph=retain)
    return torch.cat([x.reshape(-1) for x in values])


def paths(seed, arm):
    name = f"{TAG}_{seed}_{arm}"
    return ROOT / "weights" / f"{name}.pt", ROOT / "weights" / f"{name}_resume.pt", R / f"{name}_curve.csv"


def new_model(native, seed, arm):
    architecture = arm.split("_")[0]
    model, meta = initial(native, seed, architecture)
    return model, meta["sha256"]


def audit(seed):
    rng = torch.Generator().manual_seed(seed)
    errors = torch.randn(3, 4, 2, FRAMES, 2, 2, dtype=torch.float64, generator=rng).requires_grad_()
    mean_loss, wave_case = loss_components(errors)
    g_total, = torch.autograd.grad(errors.square().mean(), (errors,), retain_graph=True)
    gd, = torch.autograd.grad(mean_loss + wave_case.mean(), (errors,))
    torch.testing.assert_close(gd, g_total, rtol=0, atol=1.e-15)
    left = torch.tensor([2., 0., .4], dtype=torch.float64)
    right = torch.tensor([-1., 3., .4], dtype=torch.float64)
    ordinary, projected, cos = projected_pair(left, right)
    assert cos < 0 and (ordinary - projected).norm() > 0
    torch.testing.assert_close(ordinary.norm(), projected.norm(), rtol=0, atol=1.e-15)
    a, b, cos_compatible = projected_pair(left, left+1)
    assert cos_compatible > 0
    torch.testing.assert_close(a, b, rtol=0, atol=1.e-15)
    result = dict(supervised_gradient_decomposition=True, matching_temporal_norm=True,
                  compatible_updates_identical=True, conflicted_turn=float((projected-ordinary).norm()))
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(result, indent=2) + "\n")


def fit(native, source, dev, seed, arm, steps, fingerprint):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent = new_model(native, seed, arm)
    params = tuple(model.parameters())
    sizes = [p.numel() for p in params]
    use_mixed = arm.endswith("_mixed")
    apply_projection = not arm.endswith("_plain")
    config = dict(seed=seed, arm=arm, steps=STEPS, unroll=LEADS, parent=parent, schedule=fingerprint,
                  params=sum(sizes), code=sha(Path(__file__)), backbone=sha(CHECKPOINT),
                  gradient_evaluations_per_step=3)
    published, resume, csv_path = paths(seed, arm)
    opt = torch.optim.AdamW(params, lr=.00042, weight_decay=1.e-5)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00003)
    offset, calls, seconds, curve = 0, 0, 0., []
    if resume.exists():
        record = torch.load(resume, map_location="cpu", weights_only=False)
        assert record["config"] == config
        offset, calls, seconds, curve = (record[k] for k in ("step", "calls", "seconds", "curve"))
        model.load_state_dict(record["model"])
        opt.load_state_dict(record["optimizer"])
        lr.load_state_dict(record["scheduler"])
        torch.set_rng_state(record["rng"])
        torch.cuda.set_rng_state_all(record["cuda_rng"])
    cases = dev.cases(200, "dev")
    traces = []

    def assess(step, trace):
        model.eval()
        observed = validation(model, native, dev, cases)
        model.train()
        row = dict(step=step, calls=calls, **observed, **trace)
        curve.append(row)
        pd.DataFrame(curve).to_csv(csv_path, index=False)
        print(seed, arm, row, flush=True)

    if not curve:
        assess(0, {})
    tick = perf_counter()
    for step, (rows, burn) in enumerate(steps[offset:], offset + 1):
        data = source.load(rows, FRAMES*(burn+LEADS))
        h = data[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                raw, a, b = model.issue(native, ctx, h, FRAMES*j)
                h = (raw+a+b).contiguous()
        opt.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn+LEADS):
            raw, a, b = model.issue(native, ctx, h, FRAMES*j)
            h = (raw+a+b).contiguous()
            errors.append((h-data[:, :, FRAMES*(j+1):FRAMES*(j+2)])/ctx[1])
        dc, waves = loss_components(torch.stack(errors))
        if use_mixed:
            first, second = (waves[0]+waves[2])*.5, (waves[1]+waves[3])*.5
        else:
            first, second = waves[:2].mean(), waves[2:].mean()
        first_grad = gradient(first, params, True)
        second_grad = gradient(second, params, True)
        dc_grad = gradient(dc, params, False)
        regular, adjusted, cos = projected_pair(first_grad, second_grad)
        final = dc_grad + (adjusted if apply_projection else regular)
        for parameter, vector in zip(params, final.split(sizes)):
            parameter.grad = vector.view_as(parameter).contiguous()
        grad = torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls += 4 * len(rows) * (burn+LEADS)
        ratio = (adjusted - regular).norm()/regular.norm().clamp_min(1.e-20)
        used_ratio = ratio if apply_projection else torch.zeros_like(ratio)
        traces.append(torch.stack((dc.detach()+waves.detach().mean(), cos, (cos < 0).to(cos.dtype), used_ratio,
                                   grad)))
        if step % 80 == 0:
            seconds += perf_counter()-tick
            values = torch.stack(traces).mean(0).tolist()
            traces.clear()
            assess(step, dict(zip(("train_loss", "gradient_cosine", "conflict_fraction",
                                   "relative_wave_gradient_change", "gradient_norm"), values)))
            state = dict(config=config, model=model.state_dict(), step=step, calls=calls)
            atomic_save(state, published)
            atomic_save(dict(**state, optimizer=opt.state_dict(), scheduler=lr.state_dict(), seconds=seconds,
                             curve=curve, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), resume)
            tick = perf_counter()


def load(native, seed, arm):
    model, parent = new_model(native, seed, arm)
    published, resume, _ = paths(seed, arm)
    state = torch.load(published, map_location="cpu", weights_only=False)
    full = torch.load(resume, map_location="cpu", weights_only=False)
    cfg = state["config"]
    assert full["config"] == cfg and full["step"] == state["step"] == STEPS
    assert cfg["parent"] == parent and cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["schedule"] == sha(R/f"{TAG}_{seed}_source.csv")
    model.load_state_dict(state["model"])
    return model.eval(), dict(seed=seed, arm=arm, sha256=sha(published), resume_sha256=sha(resume),
                              size=published.stat().st_size, calls=state["calls"], params=cfg["params"],
                              schedule=cfg["schedule"], seconds=full["seconds"], evaluations=3*STEPS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    audit(args.seed)
    native = Native()
    source, dev = Episodes("dipred", "fit"), Episodes("dipred", "dev")
    schedule, fingerprint = dataset_plan(source, args.seed)
    for arm in args.arms:
        fit(native, source, dev, args.seed, arm, schedule, fingerprint)
