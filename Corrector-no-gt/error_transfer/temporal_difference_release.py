"""Learn signed changes between future frames and reconstruct a full velocity residual."""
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

TAG = "temporal_difference_release"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
WIDTH = 28
COUPLING = .5
CHRONOLOGICAL = tuple(range(FRAMES))
INTERLEAVED = tuple(i+j for i in range(FRAMES//2) for j in (0, FRAMES//2))


def edge_operator(order, coupling):
    if sorted(order) != list(range(FRAMES)):
        raise ValueError("each physical frame must appear once")
    eye = torch.eye(FRAMES, dtype=torch.float64)
    points = eye[list(order)]
    delta = points[1:] - points[:-1]
    lifts = torch.linalg.solve(eye+coupling*(delta.T@delta), coupling*delta.T)
    return delta, lifts


class TemporalDifference(nn.Module):
    """Use a free per-frame anchor and learned signed defects on temporal edges."""
    def __init__(self, core, arm):
        super().__init__()
        self.arm = arm
        core.blocks = nn.ModuleList(FoldedFrameBlock(block) for block in core.blocks)
        self.core = core
        self.encode = nn.Conv2d(8, WIDTH, 3, stride=2, padding=1)
        self.anchor = nn.Conv2d(WIDTH, 8, 1)
        self.edge = nn.Sequential(nn.Conv2d(2*WIDTH, WIDTH, 1), nn.SiLU(), nn.Conv2d(WIDTH, 8, 1))
        for tail in (self.anchor, self.edge[-1]):
            nn.init.zeros_(tail.weight)
            nn.init.zeros_(tail.bias)
        for name, order in (("ordered", CHRONOLOGICAL), ("shuffled", INTERLEAVED)):
            _, lift = edge_operator(order, COUPLING)
            self.register_buffer(name+"_order", torch.tensor(order), persistent=False)
            self.register_buffer(name+"_lift", lift.float(), persistent=False)

    def prepare(self, prefix):
        ctx = self.core.prepare(prefix)
        center, unit = ctx[:2]
        return ctx, (prefix-center)/unit

    def inputs(self, ctx, recent, raw, correction):
        core, prefix = ctx
        center, unit = core[:2]
        x = torch.cat(((recent-center)/unit, (raw-center)/unit, correction/unit, prefix), dim=1)
        return F.silu(self.encode(x.transpose(1, 2).flatten(0, 1))).unflatten(0, (len(raw), FRAMES))

    def edge_field(self, features, arm):
        if arm == "none":
            return features.new_zeros((*features.shape[:2], 8, *features.shape[-2:]))
        if arm == "field":
            pairs = torch.cat((features, features), 2)
        else:
            order = getattr(self, arm+"_order")
            z = features.index_select(1, order)
            pairs = torch.cat((z[:, :-1], z[:, 1:]), 2)
        estimates = self.edge(pairs.flatten(0, 1)).unflatten(0, pairs.shape[:2])
        if arm == "field":
            return estimates
        lift = getattr(self, arm+"_lift")
        return (lift @ estimates.flatten(2)).unflatten(2, estimates.shape[2:])

    @staticmethod
    def unpack(packed, unit):
        return F.pixel_shuffle(packed.flatten(0, 1), 2).unflatten(0, packed.shape[:2]).transpose(1, 2)*unit

    def decode(self, ctx, features, arm):
        anchor = self.anchor(features.flatten(0, 1)).unflatten(0, features.shape[:2])
        return self.unpack(anchor+self.edge_field(features, arm), ctx[0][1])

    def issue(self, native, ctx, recent, t):
        raw, a, b = self.core.issue(native, ctx[0], recent, t)
        features = self.inputs(ctx, recent, raw, a+b)
        return raw, a, b+self.decode(ctx, features, self.arm)


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def build(native, seed, arm):
    core, parent, size = load(native, "independent", seed)
    if arm == "parent":
        return core, parent, size
    assert arm in ARMS
    return TemporalDifference(core, arm).cuda(), parent, size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  coupling=COUPLING, chronological=CHRONOLOGICAL, interleaved=INTERLEAVED, code=sha(Path(__file__)),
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
        outlet = model.edge[-1].weight.grad.norm()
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
    assert (cfg["coupling"], cfg["chronological"], cfg["interleaved"]) == (COUPLING, CHRONOLOGICAL, INTERLEAVED)
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    rng = torch.Generator().manual_seed(seed)
    edge_values = torch.randn(FRAMES-1, 2, dtype=torch.float64, generator=rng)
    anchor = torch.randn(FRAMES, 2, dtype=torch.float64, generator=rng)
    equations = {}
    for arm, ordering in (("ordered", CHRONOLOGICAL), ("shuffled", INTERLEAVED)):
        difference, lift = edge_operator(ordering, COUPLING)
        reconstructed = anchor+lift@edge_values
        left = reconstructed+COUPLING*difference.T@(difference@reconstructed)
        right = anchor+COUPLING*difference.T@(difference@anchor+edge_values)
        torch.testing.assert_close(left, right, atol=1.e-13, rtol=1.e-13)
        torch.testing.assert_close(reconstructed.mean(0), anchor.mean(0), atol=1.e-14, rtol=0.)
        equations[arm] = float((left-right).abs().max())

    torch.manual_seed(seed)
    seq = source.load(source.cases(40, "fit", seed)[:1], 40)
    prefix = seq[:, :, :FRAMES].contiguous()
    model, _, _ = build(native, seed, "ordered")
    independent, _, _ = build(native, seed, "parent")
    ctx = model.prepare(prefix)
    with torch.no_grad(), Trajectory(native) as trace:
        baseline, _ = trace.issue(independent, independent.prepare(prefix), prefix, 0)
        first, _ = trace.issue(model, ctx, prefix, 0)
        torch.testing.assert_close(first, baseline, atol=2.e-7, rtol=2.e-6)
        model.edge[-1].weight.normal_(std=.1)
        model.anchor.weight.normal_(std=.1)
        z = model.inputs(ctx, prefix, first, first-baseline)
        altered = z.clone()
        altered[:, 8] += .3
        response = {}
        for mode in (*ARMS, "none"):
            shift = (model.decode(ctx, altered, mode)-model.decode(ctx, z, mode)).abs()
            other = torch.cat((shift[:, :, :8], shift[:, :, 9:]), 2)
            response[mode] = float(other.max())
        assert response["ordered"]>0. and response["shuffled"]>0.
        assert response["field"]==0. and response["none"]==0.
    with Trajectory(native) as trace:
        parent, _ = trace.issue(model, ctx, prefix, 0)
        child, _ = trace.issue(model, ctx, parent, FRAMES)
        loss = ((child-seq[:, :, 2*FRAMES:3*FRAMES])/ctx[0][1]).square().mean()
        parent_grad, edge_grad = torch.autograd.grad(loss, (parent, model.edge[-1].weight))
    assert trace.calls == 8 and parent_grad.norm() > 0 and edge_grad.norm() > 0
    assert not any(p.requires_grad for p in native.net.parameters())
    report = dict(normal_equation_max_error=equations, other_frame_response=response,
                  first_release_max_difference=float((first-baseline).abs().max()),
                  second_window_parent_gradient=float(parent_grad.norm()), edge_gradient=float(edge_grad.norm()),
                  denoising_stages=trace.stages, two_window_denoiser_calls=trace.calls, frozen_native=True)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("audit", "train"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task == "train" else None
    for seed in args.seeds:
        if args.task == "audit":
            audit(native, source, seed)
        else:
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
