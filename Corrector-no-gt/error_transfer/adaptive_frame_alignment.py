"""A full-field corrector with learned fractional-time sampling in its latent grid."""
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
from .conditional_window_corrector import plan_for, STEPS
from .data import ROOT, Episodes
from .full_residual_train import atomic_save, validation
from .matched_full_score import load
from .matched_temporal_gradient import signature
from .multiscale_residual import trained as matched_checkpoint
from .six_window_feedback import LEADS

TAG = "adaptive_frame_alignment"
R = ROOT / "results"
ARMS = ("aligned", "tangent", "field")
FRAMES = 20
CHANNEL_GROUPS = 4
MAX_SHIFT = 4.


def coordinate(shape, axis, device):
    dims = [1] * len(shape)
    dims[axis] = shape[axis]
    return torch.arange(shape[axis], device=device).view(dims)


def read(value, index, axis):
    return value.gather(axis, index.clamp(0, value.shape[axis]-1).expand_as(value))


def sample_cubic(value, position, axis):
    """Interpolate along one index while keeping every other index fixed."""
    lower = position.floor().long()
    frac = position - lower
    left = read(value, lower-1, axis)
    base = read(value, lower, axis)
    right = read(value, lower+1, axis)
    outer = read(value, lower+2, axis)
    start_slope = .5 * (right-left)
    end_slope = .5 * (outer-base)
    interval = right-base
    return base + frac * (start_slope + frac * (
        3*interval - 2*start_slope - end_slope + frac * (start_slope + end_slope - 2*interval)))


class AlignmentBlock(nn.Module):
    def __init__(self, block, arm):
        super().__init__()
        self.spatial = block.spatial
        self.combine = block.combine
        self.lag = block.lag
        self.arm = arm
        width = self.spatial.out_channels
        assert width % CHANNEL_GROUPS == 0
        self.displacement = nn.Conv2d(width*2, 2*CHANNEL_GROUPS, 1)
        nn.init.zeros_(self.displacement.weight)
        nn.init.zeros_(self.displacement.bias)

    @staticmethod
    def offsets(logits):
        return MAX_SHIFT * logits.tanh()

    def messages(self, value, shifts):
        axis = 3 if self.arm == "field" else 1
        base = coordinate(value.shape, axis, value.device)
        offsets = shifts.unsqueeze(3)
        position = (base+offsets).clamp(0, value.shape[axis]-1)
        if self.arm == "tangent":
            slope = .5 * (read(value, base+1, axis)-read(value, base-1, axis))
            return (position-base) * slope
        return sample_cubic(value, position, axis)-value

    def forward(self, z, batch):
        local = F.silu(self.spatial(z))
        value = local.unflatten(0, (batch, FRAMES)).unflatten(2, (CHANNEL_GROUPS, -1))
        control = self.displacement(torch.cat((z, local), dim=1))
        left, right = self.offsets(control).unflatten(0, (batch, FRAMES)).chunk(2, dim=2)
        first = local.roll(self.lag, dims=1) + self.messages(value, left).reshape_as(local)
        last = local.roll(-self.lag, dims=1) + self.messages(value, right).reshape_as(local)
        return z + self.combine(torch.cat((first, local, last), dim=1))


def init(native, seed, arm):
    model, parent, size = load(native, "independent", seed)
    if arm in ARMS:
        block = model.blocks[-1]
        assert block.interaction == "independent"
        model.blocks[-1] = AlignmentBlock(block, arm).cuda()
    return model, parent, size


def paths(seed, arm):
    name = f"{TAG}_{seed}_{arm}"
    return ROOT / "weights" / f"{name}.pt", ROOT / "weights" / f"{name}_resume.pt", R / f"{name}_curve.csv"


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent, _ = init(native, seed, arm)
    plan = plan_for(source, seed)
    config = dict(seed=seed, arm=arm, parent=parent, code=sha(Path(__file__)), backbone=sha(CHECKPOINT),
                  schedule=signature(plan), steps=STEPS, unroll=LEADS, max_shift=MAX_SHIFT,
                  parameters=sum(p.numel() for p in model.parameters()), channel_groups=CHANNEL_GROUPS,
                  extra_label_calls=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    best, resume, curvefile = paths(seed, arm)
    offset, calls, elapsed, curve = 0, 0, 0., []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu")
        assert state["config"] == config
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        offset, calls, elapsed, curve = [state[k] for k in ("step", "calls", "seconds", "curve")]

    cases = dev.cases(200, "dev")

    def record(step, stats):
        model.eval()
        val = validation(model, native, dev, cases)
        model.train()
        if not curve or val["primary"] < min(q["primary"] for q in curve):
            atomic_save(dict(config=config, model=model.state_dict(), step=step, metric=val), best)
        curve.append(dict(step=step, calls=calls, seconds=elapsed, **val, **stats))
        print(seed, arm, step, val, stats, flush=True)

    model.train()
    if not curve:
        record(0, {})
    start = perf_counter()
    interval = []
    for step, (batch, burn) in enumerate(plan[offset:], offset+1):
        seq = source.load(batch, 20*(burn+LEADS))
        h = seq[:, :, :20].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, 20*j)
        optimizer.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, 20*j)
            errors.append(((h-seq[:, :, 20*(j+1):20*(j+2)])/ctx[1]).square().mean())
        loss = torch.stack(errors).mean()
        loss.backward()
        block = model.blocks[-1]
        displacement_gradient = block.displacement.weight.grad.norm()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4*len(batch)*(burn+LEADS)
        interval.append([errors[0].item(), errors[-1].item(), loss.item(), gradient.item(),
                         displacement_gradient.item()])
        if step % 80 == 0:
            elapsed += perf_counter()-start
            means = np.mean(interval, axis=0)
            record(step, dict(zip(("train_first", "train_last", "train_mse", "gradient", "offset_gradient"), means)))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls, seconds=elapsed,
                             curve=curve), resume)
            pd.DataFrame(curve).to_csv(curvefile, index=False)
            start = perf_counter()
            interval.clear()


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm == "simple":
        return matched_checkpoint(native, seed, arm, last)
    model, parent, size = init(native, seed, arm)
    if arm == "parent":
        return model.eval(), dict(seed=seed, arm=arm, size=size, sha256=parent)
    assert arm in ARMS
    best, resume, _ = paths(seed, arm)
    state = torch.load(resume, map_location="cpu")
    path = resume if last else best
    ck = state if last else torch.load(best, map_location="cpu")
    cfg = state["config"]
    assert state["step"] == STEPS and cfg == ck["config"]
    assert cfg["parent"] == parent and cfg["code"] == sha(Path(__file__)) and cfg["backbone"] == sha(CHECKPOINT)
    if not last:
        assert ck["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    model.load_state_dict(ck["model"])
    return model.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path), steps=STEPS,
                              selected=ck["step"], calls=state["calls"], exposures=0, seconds=state["seconds"],
                              schedule=cfg["schedule"], parameters=cfg["parameters"])


def audit(native, source, seed):
    case = source.cases(40, "fit", seed)[0]
    batch = source.load([case], 40)
    history = batch[:, :, :FRAMES].contiguous()
    base, _, _ = init(native, seed, "parent")
    with torch.no_grad():
        expected, _ = release(base, native, base.prepare(history), history, 0)
    rows = []
    for arm in ARMS:
        model, _, _ = init(native, seed, arm)
        ctx = model.prepare(history)
        stages = []
        def visit(_, args):
            if len(stages) % 4 == 0:
                assert args[0].count_nonzero() == 0
            stages.append(int(args[1][0]))
        hook = native.net.net.register_forward_pre_hook(visit)
        try:
            first, _ = release(model, native, ctx, history, 0)
            torch.testing.assert_close(first, expected, rtol=0, atol=0)
            second, _ = release(model, native, ctx, first, FRAMES)
            loss = ((second-batch[:, :, 40:60])/ctx[1]).square().mean()
            dw = model.blocks[-1].displacement.weight
            grad_history, grad_shift = torch.autograd.grad(loss, (first, dw))
        finally:
            hook.remove()
        assert all(x.isfinite().all() and x.norm()>0 for x in (grad_history, grad_shift))
        assert stages == [99,66,33,0]*2
        rows.append(dict(arm=arm, file=case["file"], start=case["start"], native_calls=stages,
                         identical_release=True, previous_gradient=float(grad_history.norm()),
                         displacement_gradient=float(grad_shift.norm())))
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(rows, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("audit", "train"))
    p.add_argument("--seeds", type=int, nargs="+", default=(42,))
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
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
