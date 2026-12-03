"""Test transverse equivariance inside the Corrector on unchanged DiPred trajectories."""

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
from .full_residual import FrameBlock
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .six_window_feedback import LEADS

TAG = "reflection_residual_readout"
R = ROOT/"results"
FRAMES = 20
WIDTH = 11
ARMS = ("physical_ordered", "physical_independent", "scalar_ordered", "plain_ordered", "plain_independent")


def reflection(field, representation):
    mirrored = field.flip(-2)
    if representation=="physical":
        sign = field.new_tensor([1., -1.] * (field.shape[1]//2))[None, :, None, None, None]
        mirrored = mirrored*sign
    return mirrored


class ResidualReadout(nn.Module):
    def __init__(self, representation, interaction):
        super().__init__()
        self.representation = representation
        self.encode = nn.Conv2d(8, WIDTH, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList([FrameBlock(WIDTH, lag, interaction) for lag in (1,4)])
        self.decode = nn.Conv2d(WIDTH, 8, 1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def base(self, x):
        features = F.silu(self.encode(x.transpose(1, 2).flatten(0,1)))
        for block in self.blocks:
            features = block(features, len(x))
        return F.pixel_shuffle(self.decode(features), 2).unflatten(0, (len(x), FRAMES)).transpose(1,2)

    def forward(self, x, mode=None):
        representation = self.representation if mode is None else mode
        if representation=="plain":
            return self.base(x)
        a, b = self.base(torch.cat((x, reflection(x, representation)))).chunk(2)
        return .5*(a+reflection(b, representation))


class ReflectionResidual(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        representation, order = arm.rsplit("_", 1)
        interaction = "temporal" if order=="ordered" else "independent"
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core = core
        self.readout = ResidualReadout(representation, interaction)

    def prepare(self, prefix):
        ctx = self.core.prepare(prefix)
        center, unit = ctx[:2]
        return ctx, (prefix-center)/unit

    def parts(self, native, context, history, t):
        ctx, observed = context
        center, unit = ctx[:2]
        raw, a, b = self.core.issue(native, ctx, history, t)
        x = torch.cat((observed, (history-center)/unit, (raw-center)/unit, (a+b)/unit), dim=1)
        return raw, a, b, x

    def issue(self, native, context, history, t):
        raw, a, b, x = self.parts(native, context, history, t)
        return raw, a, b+self.readout(x)*context[0][1]


def build(native, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    base, sha256, _ = load(native, "independent", seed)
    return ReflectionResidual(base, arm).cuda(), sha256


def paths(seed, arm):
    name = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{name}.pt", ROOT/"weights"/f"{name}_resume.pt", R/f"{name}_curve.csv"


def audit(native, source, seed):
    case = source.cases(40, "fit", seed)[0]
    measured = source.load([case], 40)
    prefix = measured[:, :, :FRAMES].contiguous()
    base, _, _ = load(native, "independent", seed)
    plain, _ = release(base, native, base.prepare(prefix), prefix, 0)
    x = torch.randn((2,8,20,32,64), device="cuda")
    results = []
    for arm in ARMS:
        model, _ = build(native, seed, arm)
        ctx = model.prepare(prefix)
        with Trajectory(native) as trace:
            first, raw = trace.issue(model, ctx, prefix, 0)
            following, _ = trace.issue(model, ctx, first, FRAMES)
            objective = (following-measured[:, :, 2*FRAMES:3*FRAMES]).square().mean()
            history_gradient, parameter_gradient = torch.autograd.grad(objective, (first, model.readout.decode.weight))
            assert trace.calls==8
        torch.testing.assert_close(first, plain, rtol=2.e-6, atol=2.e-7)
        torch.testing.assert_close(raw, native(prefix), rtol=0, atol=0)
        assert min(history_gradient.norm().item(), parameter_gradient.norm().item())>0.
        with torch.no_grad():
            model.readout.decode.weight.normal_(std=.1)
            model.readout.decode.bias.normal_(std=.1)
            y = model.readout(x)
            physical = (model.readout(reflection(x, "physical"))-reflection(y, "physical")).abs().max().item()
            scalar = (model.readout(reflection(x, "scalar"))-reflection(y, "scalar")).abs().max().item()
            if arm.startswith("physical"):
                assert physical<2.e-6 and scalar>1.e-6
            elif arm.startswith("scalar"):
                assert scalar<2.e-6 and physical>1.e-6
            update = x.clone()
            update[:, 4:6, 7] += .1
            difference = model.readout(update)-y
            cross = torch.cat((difference[:, :, :7], difference[:, :, 8:]), dim=2).abs().max().item()
            assert cross>1.e-7 if arm.endswith("ordered") else cross==0.
        results.append(dict(arm=arm, original_sample=True, labels=(99,66,33,0),
                            first_output_delta=(first-plain).abs().max().item(), physical_equivariance_error=physical,
                            scalar_equivariance_error=scalar, other_frame_response=cross,
                            child_history_grad=history_gradient.norm().item(), child_readout_grad=parameter_gradient.norm().item()))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(results, indent=2)+"\n")
    print(pd.DataFrame(results).round(7).to_string(index=False), flush=True)


def train(native, source, dev, seed, arm):
    model, parent = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(seed=seed, arm=arm, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  code=sha(Path(__file__)), backbone=sha(CHECKPOINT), exposures=0)
    best, resume, history = paths(seed, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    offset, calls, elapsed, curve = 0, 0, 0., []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["config"]==config
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rate.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset, calls, elapsed, curve = (state[k] for k in ("step", "calls", "seconds", "curve"))
    devcases = dev.cases(200, "dev")

    def report(step, fields):
        model.eval()
        metrics = validation(model, native, dev, devcases)
        model.train()
        if not curve or metrics["primary"]<min(row["primary"] for row in curve):
            atomic_save(dict(config=config, step=step, metric=metrics, model=model.state_dict()), best)
        curve.append(dict(step=step, calls=calls, seconds=elapsed, **metrics, **fields))
        print(seed, arm, step, metrics, flush=True)

    if not curve:
        report(0, {})
    collected = []
    started = perf_counter()
    for step, (rows, burn) in enumerate(plan[offset:], offset+1):
        truth = source.load(rows, FRAMES*(burn+LEADS))
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        unit = ctx[0][1]
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, FRAMES*j)
        optimizer.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, FRAMES*j)
            label = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            errors.append(((h-label)/unit).square().mean())
        loss = torch.stack(errors).mean()
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        rate.step()
        calls += 4*len(rows)*(burn+LEADS)
        collected.append((loss.detach().item(), errors[-1].detach().item(), gradient.item()))
        if step%80==0:
            elapsed += perf_counter()-started
            values = np.mean(collected, axis=0)
            report(step, dict(zip(("train_mse", "train_tail_mse", "gradient"), values)))
            state = dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=rate.state_dict(),
                         rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls,
                         seconds=elapsed, curve=curve)
            atomic_save(state, resume)
            pd.DataFrame(curve).to_csv(history, index=False)
            collected.clear()
            started = perf_counter()


def trained(native, seed, arm, last=False):
    from .multiscale_residual import trained as matched_simple

    if arm=="simple":
        return matched_simple(native, seed, "simple", last=last)
    if arm=="parent":
        model, digest, size = load(native, "independent", seed)
        return model, dict(seed=seed, arm=arm, size=size, sha256=digest, parameters=sum(p.numel() for p in model.parameters()))
    best, resume, _ = paths(seed, arm)
    path = resume if last else best
    training = torch.load(resume, map_location="cpu", weights_only=False)
    state = training if last else torch.load(best, map_location="cpu", weights_only=False)
    cfg = state["config"]
    assert training["step"]==STEPS and cfg==training["config"] and cfg["code"]==sha(Path(__file__))
    model, parent = build(native, seed, arm)
    assert parent==cfg["parent"] and cfg["backbone"]==sha(CHECKPOINT)
    if not last:
        assert state["step"]==min(training["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(state["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=state["step"], calls=training["calls"], seconds=training["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    audit(native, source, args.seed)
    dev = Episodes("dipred", "dev")
    for name in args.arms:
        train(native, source, dev, args.seed, name)
