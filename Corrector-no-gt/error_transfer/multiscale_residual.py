"""Learn complete spatial residuals in a full-rank, multiscale time representation."""
import argparse
import json
import math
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
from .six_window_feedback import LEADS

TAG = "multiscale_residual"
R = ROOT / "results"
FRAMES = 20
LEARNERS = ("ordered", "interleaved")
ARMS = (*LEARNERS, "field", "simple")
INTERLEAVED = tuple(i + j for i in range(5) for j in (0, 10, 5, 15))


def time_basis(order):
    """Weighted Haar basis over a binary partition of twenty physical frames."""
    if sorted(order) != list(range(FRAMES)):
        raise ValueError("expected a permutation of the physical frames")
    vectors = [torch.full((FRAMES,), 1 / math.sqrt(FRAMES), dtype=torch.float64)]
    parents = [0]
    widths = [FRAMES]

    def split(frames, parent):
        if len(frames) == 1:
            return
        half = len(frames) // 2
        left, right = frames[:half], frames[half:]
        a, b = len(left), len(right)
        v = torch.zeros(FRAMES, dtype=torch.float64)
        v[list(left)] = -math.sqrt(b / (a * (a + b)))
        v[list(right)] = math.sqrt(a / (b * (a + b)))
        index = len(vectors)
        vectors.append(v)
        parents.append(parent)
        widths.append(a + b)
        split(left, index)
        split(right, index)

    split(order, 0)
    return torch.stack(vectors), torch.tensor(parents), torch.tensor(widths)


class MultiscaleBlock(nn.Module):
    """Route spatial features through full-rank time coordinates in the final block."""
    def __init__(self, block, arm):
        super().__init__()
        self.spatial = block.spatial
        self.combine = block.combine
        if arm == "field":
            basis = torch.eye(FRAMES)
            parents = torch.arange(FRAMES)
            widths = torch.ones(FRAMES)
        elif arm in LEARNERS:
            order = tuple(range(FRAMES)) if arm == "ordered" else INTERLEAVED
            basis, parents, widths = time_basis(order)
        else:
            raise ValueError(arm)
        self.set_coordinates(basis, parents, widths)
        with torch.no_grad():
            left, current, right = self.combine.weight.chunk(3, dim=1)
            folded = current + left.roll(-block.lag, dims=1) + right.roll(block.lag, dims=1)
            self.combine.weight.copy_(torch.cat((folded, torch.zeros_like(left), torch.zeros_like(right)), dim=1))

    def set_coordinates(self, basis, parents, widths):
        self.register_buffer("basis", basis.float(), persistent=False)
        self.register_buffer("parents", parents, persistent=False)
        self.register_buffer("norm", widths.float().sqrt().view(1, FRAMES, 1), persistent=False)

    def forward(self, z, n):
        spatial = self.spatial(z)
        frame = F.silu(spatial)
        pre = spatial.reshape(n, FRAMES, -1)
        coefficients = torch.matmul(self.basis, pre) / self.norm
        coarse = coefficients.index_select(1, self.parents)
        signed = coefficients.tanh()
        joint = signed * coarse.tanh()
        details = torch.matmul(self.basis.T, torch.cat((signed, joint), dim=2) * self.norm)
        detail, conditional = details.chunk(2, dim=2)
        update = self.combine(torch.cat((frame, detail.reshape_as(frame), conditional.reshape_as(frame)), dim=1))
        return z + update


def init(native, arm, seed):
    model, parent, _ = load(native, "matched_simple" if arm == "simple" else "independent", seed)
    if arm in (*LEARNERS, "field"):
        block = model.blocks[-1]
        assert block.interaction == "independent"
        model.blocks[-1] = MultiscaleBlock(block, arm).cuda()
    return model, parent


def paths(seed, arm):
    stem = f"{TAG}_{seed}_{arm}"
    return ROOT / "weights" / f"{stem}.pt", ROOT / "weights" / f"{stem}_resume.pt", R / f"{stem}_curve.csv"


def fit(native, source, dev, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent = init(native, arm, seed)
    plan = plan_for(source, seed)
    config = dict(seed=seed, arm=arm, parent=parent, schedule=signature(plan), steps=STEPS, unroll=LEADS,
                  parameters=sum(p.numel() for p in model.parameters()), backbone=sha(CHECKPOINT),
                  code=sha(Path(__file__)), extra_label_calls=0)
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
        offset, calls, elapsed, curve = (state[k] for k in ("step", "calls", "seconds", "curve"))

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
        seq = source.load(batch, 20 * (burn+LEADS))
        h = seq[:, :, :20].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                h, _ = release(model, native, ctx, h, 20*j)
        optimizer.zero_grad(set_to_none=True)
        errors = []
        for j in range(burn, burn+LEADS):
            h, _ = release(model, native, ctx, h, 20*j)
            errors.append(((h - seq[:, :, 20*(j+1):20*(j+2)]) / ctx[1]).square().mean())
        loss = torch.stack(errors).mean()
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4 * len(batch) * (burn+LEADS)
        interval.append([v.item() for v in errors] + [gradient.item()])
        if step % 80 == 0:
            elapsed += perf_counter() - start
            means = np.mean(interval, axis=0)
            record(step, dict(train_first=means[0], train_last=means[-2],
                              train_mse=means[:-1].mean(), gradient=means[-1]))
            atomic_save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls, seconds=elapsed,
                             curve=curve), resume)
            pd.DataFrame(curve).to_csv(curvefile, index=False)
            start = perf_counter()
            interval.clear()


def trained(native, seed, arm, last=False):
    best, resume, _ = paths(seed, arm)
    state = torch.load(resume, map_location="cpu")
    ck = state if last else torch.load(best, map_location="cpu")
    path = resume if last else best
    config = ck["config"]
    assert state["step"] == STEPS and config == state["config"]
    assert config["backbone"] == sha(CHECKPOINT) and config["code"] == sha(Path(__file__))
    if not last:
        assert ck["step"] == min(state["curve"], key=lambda row: row["primary"])["step"]
    net, parent = init(native, arm, seed)
    assert config["parent"] == parent
    net.load_state_dict(ck["model"])
    return net.eval(), dict(seed=seed, arm=arm, size=path.stat().st_size, sha256=sha(path),
                            steps=STEPS, selected=ck["step"], calls=state["calls"], exposures=0,
                            seconds=state["seconds"], schedule=config["schedule"], parameters=config["parameters"])


def audit(native, source, seed):
    chronological, _, _ = time_basis(tuple(range(FRAMES)))
    interleaved, _, _ = time_basis(INTERLEAVED)
    for basis in (chronological, interleaved):
        torch.testing.assert_close(basis @ basis.T, torch.eye(FRAMES, dtype=basis.dtype), atol=1.e-12, rtol=0.)
    assert (chronological[-1].nonzero().flatten().diff() == 1).all()
    assert (interleaved[-1].nonzero().flatten().diff() > 1).all()

    case = source.cases(40, "fit", seed)[0]
    seq = source.load([case], 40)
    history = seq[:, :, :20].contiguous()
    plain, _ = init(native, "parent", seed)
    with torch.no_grad():
        expected, _ = release(plain, native, plain.prepare(history), history, 0)
    results = []
    for arm in (*LEARNERS, "field"):
        net, _ = init(native, arm, seed)
        ctx = net.prepare(history)
        native_calls = []

        def monitor(_, args):
            if len(native_calls) % 4 == 0:
                assert args[0].count_nonzero() == 0
            native_calls.append(int(args[1][0]))

        hook = native.net.net.register_forward_pre_hook(monitor)
        try:
            first, _ = release(net, native, ctx, history, 0)
            torch.testing.assert_close(first, expected, rtol=2.e-6, atol=2.e-7)
            second, _ = release(net, native, ctx, first, 20)
            error = ((second - seq[:, :, 40:60]) / ctx[1]).square().mean()
            block = net.blocks[-1]
            history_grad, weights_grad = torch.autograd.grad(error, (first, block.combine.weight))
        finally:
            hook.remove()
        gradients = [float(g.norm()) for g in (history_grad, *weights_grad.chunk(3, dim=1))]
        assert native_calls == [99, 66, 33, 0] * 2 and all(math.isfinite(v) and v > 0 for v in gradients)
        results.append(dict(arm=arm, source_file=case["file"], start=case["start"], native_calls=native_calls,
                            init_max_difference=float((first.detach()-expected).abs().max()),
                            gradient_to_first_release=gradients[0], weight_gradients=gradients[1:]))
    (R / f"{TAG}_{seed}_audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("train", "audit"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42,))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    native = Native()
    source = Episodes("dipred", "fit")
    dev = Episodes("dipred", "dev") if args.task == "train" else None
    for seed in args.seeds:
        if args.task == "audit":
            audit(native, source, seed)
        else:
            for arm in args.arms:
                fit(native, source, dev, seed, arm)
