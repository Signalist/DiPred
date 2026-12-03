"""Fit a full residual corrector whose spatial blocks learn signed temporal messages."""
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
from .data import Episodes, ROOT
from .full_residual import FullResidual
from .full_residual_rate import load_measured
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load as reference_model
from .matched_simple_control import BATCH, STEPS, VALIDATE, curriculum, paths as simple_paths, schedule_digest

TAG = "temporal_difference_attention"
R = ROOT / "results"
LEARNERS = ("ordered", "fixed")
ARMS = (*LEARNERS, "field")
FRAMES = 20
WIDTH = 32
HEADS = 4


class DifferenceAttention(nn.Module):
    def __init__(self, arm, freq_scale):
        super().__init__()
        self.arm = arm
        self.spatial = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        self.project = nn.Conv2d(WIDTH, 3 * WIDTH, 1)
        channels = WIDTH // HEADS
        freq = freq_scale * torch.exp(-torch.arange(0, channels, 2) * (2.3 / channels))
        phase = torch.arange(FRAMES)[:, None] * freq[None, :]
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("cos", phase.cos(), persistent=False)

    def tokens(self, z, batch):
        size = z.shape[-2:]
        triples = self.project(z).unflatten(0, (batch, FRAMES)).unflatten(2, (3, HEADS, -1))
        return triples.permute(2, 0, 5, 6, 3, 1, 4).reshape(3, batch * size[0] * size[1], HEADS, FRAMES, -1)

    def rotate(self, x):
        real, imag = x[..., ::2], x[..., 1::2]
        return torch.stack((real * self.cos - imag * self.sin,
                            real * self.sin + imag * self.cos), -1).flatten(-2)

    def message(self, features, batch, arm):
        q, k, v = self.tokens(features, batch).unbind(0)
        if arm == "fixed":
            score = (q * k).sum(dim=-1, keepdim=True) / q.shape[-1]**.5
            update = score.tanh() * v
        else:
            if arm == "ordered":
                q, k = self.rotate(q), self.rotate(k)
            weights = ((q @ k.transpose(-1, -2)) / q.shape[-1]**.5).softmax(dim=-1)
            centered = v - v[:, :, :1]
            update = weights @ centered - centered
        return update.reshape(batch, *features.shape[-2:], HEADS, FRAMES, -1).permute(
            0, 4, 3, 5, 1, 2).reshape_as(features)

    def forward(self, z, batch):
        local = F.silu(self.spatial(z))
        return z + local + self.message(local, batch, self.arm)


def build(arm):
    model = FullResidual(WIDTH, "independent", architecture="decoder", target="direct")
    model.blocks = nn.ModuleList(DifferenceAttention(arm, freq) for freq in (.51, .20))
    return model.cuda()


def paths(seed, arm):
    token = f"{TAG}_{seed}_{arm}"
    return ROOT / "weights" / f"{token}.pt", ROOT / "weights" / f"{token}_resume.pt", R / f"{token}_curve.csv"


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build(arm)
    plan = curriculum(source, seed)
    config = dict(seed=seed, arm=arm, parameters=sum(p.numel() for p in model.parameters()),
                  steps=STEPS, batch=BATCH, schedule=schedule_digest(plan),
                  checkpoints=list(range(VALIDATE, STEPS + 1, VALIDATE)), code=sha(Path(__file__)),
                  backbone=sha(CHECKPOINT), heads=HEADS, width=WIDTH, extra_label_calls=0,
                  source_files=[r["file"] for r in source.rows])
    selected, resume, log = paths(seed, arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.0001)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00016)
    dev_cases = dev.cases(200, "dev")
    source_cases = [dict(row, start=0) for row in source.rows]
    offset, calls, elapsed, curve, best = 0, 0, 0., [], np.inf
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["config"] == config
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        clock.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset, calls, elapsed, curve, best = (state[k] for k in ("step", "calls", "seconds", "curve", "best"))
    local = []
    tick = perf_counter()
    for step, (rows, burn, length) in enumerate(plan[offset:], offset + 1):
        truth = load_measured(source, rows, FRAMES * (burn + length), "timing")
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                raw, a, b = model.issue(native, ctx, h, FRAMES * j)
                h = (raw + a + b).contiguous()
        opt.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn + length):
            raw, a, b = model.issue(native, ctx, h, FRAMES * j)
            h = (raw + a + b).contiguous()
            target = truth[:, :, FRAMES * (j+1):FRAMES * (j+2)]
            errors.append(((h - target) / ctx[1]).square().mean())
        loss = torch.stack(errors).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        clock.step()
        calls += 4 * len(rows) * (burn + length)
        local.append((loss.detach(), grad.detach()))
        if step % VALIDATE == 0:
            model.eval()
            dev_scores = validation(model, native, dev, dev_cases)
            source_scores = validation(model, native, source, source_cases)
            model.train()
            loss_mean, grad_mean = torch.stack([torch.stack(value) for value in local]).mean(0).tolist()
            local.clear()
            row = dict(step=step, calls=calls, recent_loss=loss_mean, recent_gradient=grad_mean,
                       **{f"dev_{k}": v for k, v in dev_scores.items()},
                       **{f"source_{k}": v for k, v in source_scores.items()})
            curve.append(row)
            if dev_scores["primary"] < best:
                best = dev_scores["primary"]
                atomic_save(dict(config=config, model=model.state_dict(), step=step, dev=dev_scores), selected)
            pd.DataFrame(curve).to_csv(log, index=False)
            print(seed, arm, row, flush=True)
        if step % 40 == 0:
            elapsed += perf_counter() - tick
            atomic_save(dict(config=config, model=model.state_dict(), step=step, calls=calls, best=best,
                             optimizer=opt.state_dict(), scheduler=clock.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), curve=curve, seconds=elapsed), resume)
            tick = perf_counter()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "parent":
        model, digest, size = reference_model(native, "independent", seed)
        return model, dict(seed=seed, arm=arm, sha256=digest, size=size)
    if arm == "simple":
        model, _, _ = reference_model(native, "matched_simple", seed)
        best, end, _ = simple_paths(seed)
    else:
        model = build(arm)
        best, end, _ = paths(seed, arm)
    complete = torch.load(end, map_location="cpu", weights_only=False)
    ck = complete if last else torch.load(best, map_location="cpu", weights_only=False)
    config = complete["config"]
    assert config == ck["config"] and config["backbone"] == sha(CHECKPOINT) and complete["step"] == STEPS
    if arm != "simple":
        assert config["code"] == sha(Path(__file__))
    if not last:
        assert ck["step"] == min(complete["curve"], key=lambda row: row["dev_primary"])["step"]
    model.load_state_dict(ck["model"])
    path = end if last else best
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=ck["step"], calls=complete["calls"], exposures=0, seconds=complete["seconds"],
                              schedule=config["schedule"], parameters=config["parameters"])


def audit_operator(seed):
    torch.manual_seed(seed)
    model = build("ordered")
    block = model.blocks[0]
    x = torch.randn(FRAMES, WIDTH, 2, 3, device="cuda")
    changed = x.clone()
    changed[3] += .5
    with torch.no_grad():
        fixed = block.message(x, 1, "fixed")
        fixed_after = block.message(changed, 1, "fixed")
        torch.testing.assert_close(fixed[:3], fixed_after[:3], atol=0, rtol=0)
        torch.testing.assert_close(fixed[4:], fixed_after[4:], atol=0, rtol=0)
        propagates = float((block.message(x, 1, "ordered")[-1] -
                            block.message(changed, 1, "ordered")[-1]).square().mean().sqrt())
        assert propagates > 0
        constant = x[:1].expand_as(x).contiguous()
        torch.testing.assert_close(block.message(constant, 1, "ordered"), torch.zeros_like(x), rtol=0, atol=5.e-7)
    return propagates


def audit(native, source, seed, propagates):
    torch.manual_seed(seed)
    model = build("ordered")
    block = model.blocks[0]
    truth = source.load(source.cases(40, "fit", seed)[:1], 40)
    prefix = truth[:, :, :FRAMES].contiguous()
    ctx = model.prepare(prefix)
    with Trajectory(native) as trace:
        first, _ = trace.issue(model, ctx, prefix, 0)
        output, _ = trace.issue(model, ctx, first, FRAMES)
        loss = ((output - truth[:, :, 2 * FRAMES:3 * FRAMES]) / ctx[1]).square().mean()
        history_gradient, operator_gradient = torch.autograd.grad(loss, (first, block.project.weight))
        assert trace.calls == 8 and min(history_gradient.norm(), operator_gradient.norm()) > 0
    native_frozen = not any(p.requires_grad for p in native.net.parameters())
    assert native_frozen
    values = dict(seed=seed, other_frame_message_rms=propagates, fixed_invariant=True, constant_difference_zero=True,
                  stages=trace.stages, sample_denoiser_calls=trace.calls, native_frozen=native_frozen,
                  history_gradient=float(history_gradient.norm()), attention_gradient=float(operator_gradient.norm()))
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(values, indent=2) + "\n")
    print(values, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("all", "audit", "train"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    native = Native()
    synthetic = {seed: audit_operator(seed) for seed in args.seeds} if args.task in ("all", "audit") else {}
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task in ("all", "train") else None
    for seed in args.seeds:
        if args.task in ("all", "audit"):
            audit(native, source, seed, synthetic[seed])
        if args.task in ("all", "train"):
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
