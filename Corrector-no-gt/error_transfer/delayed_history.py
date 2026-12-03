"""Test whether an earlier autonomous release improves residual prediction."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import STEPS, plan_for
from .data import Episodes, ROOT
from .downstream_residual import DownstreamResidual, WIDTH
from .full_residual_train import atomic_save, validation
from .local_pulse_credit import Trajectory
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_simple
from .six_window_feedback import LEADS

TAG = "delayed_history"
R = ROOT / "results"
LEARNERS = ("ordered", "shuffled")
ARMS = (*LEARNERS, "field")
FRAMES = 20
ORDER_SEED = 7927
ORDER_COUNT = 32


@dataclass
class History:
    """Per-rollout context. The stored window ends where the next input starts."""
    core: tuple
    older: torch.Tensor


class DelayedHistory(DownstreamResidual):
    def __init__(self, core, arm):
        super().__init__(core)
        self.arm = arm
        rng = torch.Generator().manual_seed(ORDER_SEED)
        orders = torch.stack([torch.randperm(FRAMES, generator=rng) for _ in range(ORDER_COUNT)])
        self.register_buffer("orders", orders, persistent=False)

    def prepare(self, prefix):
        return History(self.core.prepare(prefix), prefix)

    def donor(self, older, recent, t, arm):
        if t < 2 * FRAMES or arm == "ordered":
            return older
        if arm == "shuffled":
            return older.index_select(2, self.orders[(t // FRAMES - 2) % len(self.orders)])
        return recent

    def read_delta(self, core, recent, raw, correction, donor):
        center, unit = core[:2]
        channels = torch.cat(((recent-center)/unit, (raw-center)/unit, correction/unit, (donor-center)/unit), 1)
        values = self.read(channels.contiguous(memory_format=torch.channels_last_3d))
        frames = F.pixel_shuffle(values.transpose(1, 2).flatten(0, 1), 2)
        return frames.unflatten(0, (len(raw), FRAMES)).transpose(1, 2) * unit

    def issue(self, native, context, recent, t):
        raw, a, b = self.core.issue(native, context.core, recent, t)
        donor = self.donor(context.older, recent, t, self.arm)
        delta = self.read_delta(context.core, recent, raw, a+b, donor)
        context.older = recent
        return raw, a, b+delta


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT/"weights"/f"{stem}.pt", ROOT/"weights"/f"{stem}_resume.pt", R/f"{stem}_curve.csv"


def build(native, seed, arm):
    core, parent, size = load(native, "independent", seed)
    if arm == "parent":
        return core, parent, size
    assert arm in ARMS
    return DelayedHistory(core, arm).cuda(), parent, size


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = build(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(arm=arm, seed=seed, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), width=WIDTH,
                  order_seed=ORDER_SEED, order_count=ORDER_COUNT, code=sha(Path(__file__)),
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
        unit = ctx.core[1]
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
    assert cfg["order_seed"] == ORDER_SEED and cfg["order_count"] == ORDER_COUNT
    if not last:
        assert chosen["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=chosen["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    torch.manual_seed(seed)
    case = source.cases(60, "fit", seed)[0]
    seq = source.load([case], 60)
    prefix = seq[:, :, :20].contiguous()
    model, _, _ = build(native, seed, "ordered")
    ctx = model.prepare(prefix)
    independent, _, _ = build(native, seed, "parent")
    with torch.no_grad(), Trajectory(native) as trace:
        baseline, _ = trace.issue(independent, independent.prepare(prefix), prefix, 0)
        first, _ = trace.issue(model, ctx, prefix, 0)
        assert ctx.older is prefix
        torch.testing.assert_close(first, baseline, atol=2.e-7, rtol=2.e-6)
        second, _ = trace.issue(model, ctx, first, 20)
        assert ctx.older is first
        assert model.donor(first, second, 40, "ordered") is first
        assert model.donor(first, second, 40, "field") is second
        shuffled = model.donor(first, second, 40, "shuffled")
        torch.testing.assert_close(shuffled.sort(dim=2).values, first.sort(dim=2).values, atol=0, rtol=0)
        assert not torch.equal(shuffled, first)
        assert not torch.equal(model.orders[0], model.orders[1])
        model.read[-1].weight.fill_(.003)
        model.read[-1].bias.fill_(.001)
        assert trace.calls == 12
    older = first.detach().requires_grad_()
    recent = second.detach().requires_grad_()
    ctx.older = older
    with Trajectory(native) as trace:
        third, _ = trace.issue(model, ctx, recent, 40)
        assert ctx.older is recent and trace.calls == 4
        loss = ((third-seq[:, :, 60:80])/ctx.core[1]).square().mean()
        older_grad, current_grad = torch.autograd.grad(loss, (older, recent))
    assert older_grad.norm() > 0 and current_grad.norm() > 0
    assert not any(p.requires_grad for p in native.net.parameters())
    result = dict(first_release_max_difference=float((first-baseline).abs().max()),
                  third_reads_first_release=True, next_context_is_previous_input=True,
                  same_frames_under_shuffle=True, stages=trace.stages,
                  total_proposed_denoises=12, extra_native_calls=0, frozen_native=True,
                  older_gradient=float(older_grad.norm()), recent_gradient=float(current_grad.norm()))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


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
