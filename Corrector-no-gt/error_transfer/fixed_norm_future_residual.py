"""Learn the sign and physical timing of a finite residual using actual later velocities."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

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

TAG = "fixed_norm_future_residual"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
WIDTH = 15
SPATIAL = 2
AMPLITUDE = .03


def direction(field, unit):
    """Apply a common physical RMS to the tested auxiliary branch."""
    n = len(field)
    norm = torch.linalg.vector_norm(field.reshape(n, -1), dim=1).view(n, 1, 1, 1, 1)
    scale = AMPLITUDE*(field[0].numel()**.5)*unit
    return field/norm.clamp_min(1.e-12)*scale


class FixedNormResidual(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        self.arm = arm
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core = core
        self.read = nn.Sequential(nn.Conv3d(8, WIDTH, 3, stride=(1, SPATIAL, SPATIAL), padding=1), nn.SiLU(),
                                  nn.Conv3d(WIDTH, WIDTH, (3, 1, 1), padding=(1, 0, 0)), nn.SiLU(),
                                  nn.Conv3d(WIDTH, 2, 1))
        nn.init.normal_(self.read[-1].weight, std=.05)
        nn.init.zeros_(self.read[-1].bias)

    def prepare(self, prefix):
        ctx = self.core.prepare(prefix)
        center, unit = ctx[:2]
        return ctx, (prefix-center)/unit

    def components(self, native, context, history, t):
        ctx, prefix = context
        raw, a, b = self.core.issue(native, ctx, history, t)
        center, unit = ctx[:2]
        values = torch.cat(((history-center)/unit, (raw-center)/unit, (a+b)/unit, prefix), dim=1)
        coarse = self.read(values.contiguous(memory_format=torch.channels_last_3d))
        dense = coarse.repeat_interleave(SPATIAL, 3).repeat_interleave(SPATIAL, 4)
        delta = direction(dense, unit)
        if self.arm == "shuffled":
            delta = delta.flip(2)
        return raw, a, b, delta

    def issue(self, native, context, history, t):
        raw, a, b, delta = self.components(native, context, history, t)
        return raw, a, b+delta


def routes(raw, a, b, delta, arm):
    """Route only auxiliary gradients; earlier inputs retain the full feedback."""
    local_delta = delta if arm == "field" else delta.detach()
    carried_delta = delta.detach() if arm == "field" else delta
    return (raw+a+(b+local_delta)).contiguous(), (raw+a+(b+carried_delta)).contiguous()


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def build(native, seed, arm):
    core, parent, size = load(native, "independent", seed)
    if arm == "parent":
        return core, parent, size
    assert arm in ARMS
    return FixedNormResidual(core, arm).cuda(), parent, size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  amplitude=AMPLITUDE, spatial=SPATIAL, code=sha(Path(__file__)),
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
            parts = model.components(native, ctx, h, FRAMES*j)
            prediction, h = routes(*parts, arm)
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((prediction-target)/unit).square().mean())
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
    assert (cfg["amplitude"], cfg["spatial"]) == (AMPLITUDE, SPATIAL)
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    seq = source.load(source.cases(40, "fit", seed)[:1], 40)
    prefix = seq[:, :, :FRAMES].contiguous()
    torch.manual_seed(seed)
    model, _, _ = build(native, seed, "ordered")
    ctx = model.prepare(prefix)
    unit = ctx[0][1]
    result = []
    baseline = None
    for arm in ARMS:
        model.arm = arm
        with Trajectory(native) as trace:
            raw, a, b, delta = model.components(native, ctx, prefix, 0)
            assert trace.stages == [99, 66, 33, 0]
            front, history = routes(raw, a, b, delta, arm)
            torch.testing.assert_close(front, history, atol=0, rtol=0)
            amplitude = (delta/unit).square().mean().sqrt()
            torch.testing.assert_close(amplitude, unit.new_tensor(AMPLITUDE), atol=3.e-7, rtol=3.e-6)
            if baseline is None:
                baseline = delta.detach()
            expected = baseline.flip(2) if arm == "shuffled" else baseline
            torch.testing.assert_close(delta, expected, atol=0, rtol=0)
            loss = ((front-seq[:, :, FRAMES:2*FRAMES])/unit).square().mean()
            local, = torch.autograd.grad(loss, delta, retain_graph=True, allow_unused=True)
            child, _ = trace.issue(model, ctx, history, FRAMES)
            future_loss = ((child-seq[:, :, 2*FRAMES:3*FRAMES])/unit).square().mean()
            history_grad, = torch.autograd.grad(future_loss, history)
            future, = torch.autograd.grad(history, delta, grad_outputs=history_grad, allow_unused=True)
        assert trace.calls == 8 and history_grad.norm() > 0
        if arm == "field":
            assert local is not None and local.norm() > 0 and future is None
        else:
            assert local is None and future is not None and future.norm() > 0
        result.append(dict(arm=arm, amplitude=float(amplitude.detach()), chronological_equal=arm!="shuffled",
                           stages=trace.stages, two_window_native_calls=trace.calls,
                           current_branch_gradient=0. if local is None else float(local.norm()),
                           later_branch_gradient=0. if future is None else float(future.norm())))
    assert not any(p.requires_grad for p in native.net.parameters())
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("all", "audit", "train"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task in ("train", "all") else None
    for seed in args.seeds:
        if args.task in ("all", "audit"):
            audit(native, source, seed)
        if args.task in ("all", "train"):
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
