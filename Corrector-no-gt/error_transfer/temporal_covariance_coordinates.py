"""Learn full residuals in vector coordinates derived from recent velocity increments."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import FoldedFrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "temporal_covariance_coordinates"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled", "fixed")
ARMS = (*LEARNERS, "field")
FRAMES = 20
LENGTH = 8
PATCH = 4
WIDTH = 15
STRENGTH = 16.


def moment(raw, history, unit):
    timeline = torch.cat((history[:, :, -LENGTH:], raw), 2)
    increments = STRENGTH**.5 * timeline.diff(dim=2) / unit
    u, v = increments.split(1, dim=1)
    moments = torch.cat((u.square(), u * v, v.square()), 1)
    return F.avg_pool3d(moments, (LENGTH, PATCH, PATCH), stride=(1, PATCH, PATCH))


def spatial_metric(covariance, shape, arm):
    if arm == "shuffled":
        covariance = covariance.flip(-1)
    elif arm == "fixed":
        trace = (covariance[:, :1] + covariance[:, -1:]) * .5
        covariance = torch.cat((trace, torch.zeros_like(trace), trace), dim=1)
    elif arm == "field":
        covariance = covariance.mean(2, keepdim=True).expand_as(covariance)
    a, b, d = F.interpolate(covariance, size=shape, mode="trilinear", align_corners=False).split(1, 1)
    return a + 1, b, d + 1


def coordinates(covariance, shape, arm):
    """Return the explicit positive square root and its inverse for each 2x2 matrix."""
    a, b, d = spatial_metric(covariance, shape, arm)
    determinant = (a * d - b.square()).clamp_min(1.).sqrt()
    denominator = (a + d + 2 * determinant).sqrt()
    root = ((a + determinant) / denominator, b / denominator, (d + determinant) / denominator)
    u, v, w = root
    inverse = (w / determinant, -v / determinant, u / determinant)
    return root, inverse


def transform(vectors, metric):
    a, b, d = (x.unsqueeze(1) for x in metric)
    v, w = vectors.unflatten(1, (-1, 2)).split(1, dim=2)
    return torch.cat((a * v + b * w, b * v + d * w), dim=2).flatten(1, 2)


class CoordinateResidual(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core, self.arm = core, arm
        self.encode = nn.Conv3d(8, WIDTH, 3, stride=(1, 2, 2), padding=1)
        self.read = nn.Sequential(
            nn.Conv3d(WIDTH, WIDTH, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
            nn.Conv3d(WIDTH, 8, 1),
        )
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def prepare(self, prefix):
        ctx = self.core.prepare(prefix)
        center, unit = ctx[:2]
        return ctx, (prefix - center) / unit

    def fields(self, ctx, history, raw, a, b):
        center, unit = ctx[0][:2]
        return torch.cat(((history - center) / unit, (raw - center) / unit, (a + b) / unit, ctx[1]), 1)

    def decode(self, ctx, fields, covariance, arm):
        root, inverse = coordinates(covariance, fields.shape[-3:], arm)
        z = self.encode(transform(fields, inverse).contiguous(memory_format=torch.channels_last_3d))
        readout = self.read(F.silu(z)).transpose(1, 2).flatten(0, 1)
        dense = F.pixel_shuffle(readout, 2).unflatten(0, (len(fields), FRAMES)).transpose(1, 2)
        return transform(dense, root) * ctx[0][1]

    def issue(self, native, ctx, history, t):
        raw, a, b = self.core.issue(native, ctx[0], history, t)
        physical = self.fields(ctx, history, raw, a, b)
        covariance = moment(raw, history, ctx[0][1])
        return raw, a, b + self.decode(ctx, physical, covariance, self.arm)


def paths(seed,arm):
    stem=f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt",ROOT/"weights"/f"{stem}_resume.pt",R/f"{stem}_curve.csv"


def build(native,seed,arm):
    base,digest,size=load(native,"independent",seed)
    if arm=="parent":
        return base,digest,size
    assert arm in ARMS
    return CoordinateResidual(base,arm).cuda(),digest,size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  length=LENGTH, patch=PATCH, strength=STRENGTH, code=sha(Path(__file__)),
                  readout_source=sha(Path(__file__).with_name("downstream_residual.py")),
                  backbone=sha(CHECKPOINT), extra_label_calls=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    best, last, log = paths(seed, arm)
    offset, calls, seconds, curve = 0, 0, 0., []
    if last.is_file():
        saved = torch.load(last, map_location="cpu")
        assert saved["config"] == config
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, calls, seconds, curve = (saved[k] for k in ("step", "calls", "seconds", "curve"))
    cases = dev.cases(200, "dev")

    def evaluate(step, stats):
        model.eval()
        val = validation(model, native, dev, cases)
        model.train()
        if not curve or val["primary"] < min(row["primary"] for row in curve):
            atomic_save(dict(config=config, step=step, metric=val, model=model.state_dict()), best)
        curve.append(dict(step=step, calls=calls, seconds=seconds, **val, **stats))
        print(seed, arm, step, val, stats, flush=True)

    model.train()
    if not curve:
        evaluate(0, {})
    start = perf_counter()
    samples = []
    for step, (batch, burn) in enumerate(plan[offset:], offset+1):
        truth = source.load(batch, FRAMES*(burn+LEADS))
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        unit = ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, FRAMES*j)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((h-target)/unit).square().mean())
        loss = torch.stack(terms).mean()
        loss.backward()
        outlet = model.read[-1].weight.grad.norm()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        samples.append([loss.detach().item(), terms[-1].detach().item(), outlet.item(), gradient.item()])
        if step % 80 == 0:
            seconds += perf_counter()-start
            means = np.mean(samples, axis=0)
            evaluate(step, dict(zip(("train_loss", "train_last", "branch_gradient", "gradient"), means)))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls, seconds=seconds,
                             curve=curve), last)
            pd.DataFrame(curve).to_csv(log, index=False)
            start = perf_counter()
            samples.clear()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "simple":
        return matched_simple(native, seed, arm, last)
    model, parent, size = build(native, seed, arm)
    if arm == "parent":
        return model, dict(seed=seed, arm=arm, sha256=parent, size=size)
    best, end, _ = paths(seed, arm)
    state = torch.load(end, map_location="cpu")
    path = end if last else best
    chosen = state if last else torch.load(path, map_location="cpu")
    cfg = state["config"]
    assert cfg == chosen["config"] and cfg["parent"] == parent and state["step"] == STEPS
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["readout_source"] == sha(Path(__file__).with_name("downstream_residual.py"))
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    dx = torch.arange(2 * FRAMES, device="cuda", dtype=torch.float64)[None, None, :, None, None] * .1
    seq = torch.cat((dx, dx * 0), dim=1).expand(1, 2, 2 * FRAMES, 8, 8)
    history, raw = seq.split(FRAMES, dim=2)
    covariance = moment(raw, history, .4)
    expected = covariance.new_tensor((1, 0, 0))[None, :, None, None, None].expand_as(covariance)
    torch.testing.assert_close(covariance, expected)
    for arm in ARMS:
        root, inverse = coordinates(covariance, raw.shape[-3:], arm)
        torch.testing.assert_close(transform(transform(raw, inverse), root), raw)
    root, inverse = coordinates(covariance, raw.shape[-3:], "ordered")
    vectors = torch.ones_like(raw)
    white = transform(vectors, inverse)
    torch.testing.assert_close(white[:, :1], vectors[:, :1] / 2**.5)
    torch.testing.assert_close(white[:, 1:], vectors[:, 1:])
    changed = raw.clone()
    changed[:, :, -1] += .1
    torch.testing.assert_close(moment(changed, history, .4)[:, :, :-1], covariance[:, :, :-1])
    seq = source.load(source.cases(40, "fit", seed)[:1], 40)
    prefix = seq[:, :, :FRAMES].contiguous()
    model, _, _ = build(native, seed, "ordered")
    parent, _, _ = build(native, seed, "parent")
    ctx = model.prepare(prefix)
    with Trajectory(native) as trace:
        with torch.no_grad():
            expected, _ = trace.issue(parent, parent.prepare(prefix), prefix, 0)
            first, _ = trace.issue(model, ctx, prefix, 0)
            torch.testing.assert_close(first, expected, atol=2.e-7, rtol=2.e-6)
            model.read[-1].weight.normal_(std=.03)
        issued, _ = trace.issue(model, ctx, prefix, 0)
        child, _ = trace.issue(model, ctx, issued, FRAMES)
        error = ((child - seq[:, :, 2 * FRAMES:3 * FRAMES]) / ctx[0][1]).square().mean()
        parent_grad, coordinate_grad = torch.autograd.grad(error, (issued, model.encode.weight))
        assert trace.calls == 16 and min(parent_grad.norm(), coordinate_grad.norm()) > 0
    info = dict(inverse_verified=True, ordered_features_causal=True, stages=trace.stages,
                sample_denoiser_calls=trace.calls, initial=(first - expected).abs().max().item(),
                parent_gradient=float(parent_grad.norm()), coordinate_gradient=float(coordinate_grad.norm()),
                native_frozen=not any(p.requires_grad for p in native.net.parameters()))
    assert info["native_frozen"]
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("all", "audit", "train"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task in ("all", "train") else None
    for seed in args.seeds:
        if args.task in ("all", "audit"):
            audit(native, source, seed)
        if args.task in ("all", "train"):
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
