"""Predeclared DiPred contrastive screens and matched closed-loop training."""
import argparse
import csv
import time
from dataclasses import asdict

import torch

from research.temporal_residual.data import correction
from .cl_model import Arm, CLHead, auxiliary, prediction_loss
from .cl_source import CACHE, SEEDS, foundation_tape, frozen_native, frozen_simple, save_atomic

RESULTS = CACHE / "runs"
BATCH = 4
LR = .0006


def screen_arms():
    plain = [Arm("no-cl", f, 0) for f in ("X", "XP", "XPF", "XPF0", "XPF1", "XPF2", "XPF3")]
    grams = [Arm("gram", weight=w, variant=v) for v, w in [
        ("default", .005), ("default", .05), ("default", .2), ("off-diagonal", .05),
        ("distance", .05), ("dynamic", .05), ("direction-amplitude", .05)]]
    conditional = [Arm("conditional", variant=v) for v in ("default", "supcon", "continuous", "align", "same-lead")]
    cross = [Arm("cross-window", variant=v, intra=i, inter=j) for v, i, j in [
        ("default", True, False), ("default", False, True), ("default", True, True),
        ("full", True, True), ("multiscale", True, True), ("increment", True, True),
        ("trajectory-scale", True, True), ("state-propagation", True, True)]]
    diffusion = [Arm("diffusion", f) for f in ("X", "XP", "XPF", "XPF0", "XPF1", "XPF2", "XPF3")]
    controls = [Arm(m, f, random=True, intra=m == "cross-window", inter=m == "cross-window")
                for m, f in [("gram", "XP"), ("conditional", "XP"), ("cross-window", "XP"),
                             ("regime", "XP"), ("diffusion", "XPF")]]
    return plain + grams + conditional + cross + [Arm("regime",variant=v) for v in ("default","shape","flow","split","phase-flow")] + diffusion + controls


def name(arm, seed, stage, fold):
    return f"{stage}-{fold}-{arm.method}-{arm.features}-{arm.variant}-{arm.weight:g}-{int(arm.intra)}{int(arm.inter)}{int(arm.random)}-{seed}"


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cached_batch(data, ids, starts, span, device):
    windows = torch.arange(span) + starts[:, None]
    return {k: data[k][ids[:, None], windows].to(device) for k in
            ("history","backbone","simple","tape","target")}


def model_step(net, history, backbone, simple_res, tape, state):
    return net(history, backbone, simple_res, tape, state)


def predict(net, data, native=None, corrector=None):
    predictions, codes, foundations = [], [], []
    state = None
    history = data["history"][:, 0]
    for j in range(data["target"].shape[1]):
        if native is None:
            history = data["history"][:, j]
            base, corrected, tape = [data[key][:, j] for key in ("backbone","simple","tape")]
        else:
            # Stop gradients through the frozen DiPred and generated feedback. The learned
            # recurrent state carries gradients through all windows under every arm.
            with torch.no_grad():
                base, tape = foundation_tape(native, history.detach())
                corrected = base + correction(corrector, history.detach(), base)
        q, code, state = model_step(net, history, base, corrected, tape, state)
        predictions.append(q)
        codes.append(code)
        foundations.append(corrected)
        history = q.detach()
    return predictions, codes, foundations


def gradient_stats(loss, aux, weights):
    a = torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(aux, weights, retain_graph=True, allow_unused=True)
    a = torch.cat([(v if v is not None else torch.zeros_like(w)).flatten() for w, v in zip(weights, a)])
    b = torch.cat([(v if v is not None else torch.zeros_like(w)).flatten() for w, v in zip(weights, b)])
    return dict(prediction_grad_norm=float(a.norm()), cl_grad_norm=float(b.norm()),
                gradient_cosine=float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12)))


def fitting_ids(data, held_out):
    if held_out is None:
        return torch.arange(len(data["meta"]))
    return torch.tensor([i for i, record in enumerate(data["meta"])
                         if int(record["file"].split("_", 1)[0]) != held_out])


def train(arm, seed, stage, steps, fit, held_out=None):
    fold = "fit" if held_out is None else str(held_out)
    eid = name(arm, seed, stage, fold)
    RESULTS.mkdir(parents=True, exist_ok=True)
    ck = RESULTS / f"{eid}.pt"
    log = RESULTS / f"{eid}.csv"
    if ck.exists() and log.exists():
        return ck
    seed_all(seed)
    net = CLHead(arm.features).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.002)
    ids = fitting_ids(fit, held_out)
    rng = torch.Generator().manual_seed(seed + 9187)
    native = frozen_native() if stage == "closed" else None
    before = native.calls if native is not None else 0
    sr = frozen_simple(seed) if native is not None else None
    span = 9 if stage == "closed" or arm.variant == "full" else 3
    # Fixed sample starts, data order, horizon and update count across all screen arms.
    if stage in ("screen","shared-screen"):
        span = 9
    selected = []
    elapsed = time.monotonic()
    for step in range(1, steps + 1):
        sample = ids[torch.randperm(len(ids), generator=rng)[:BATCH]]
        chunk = cached_batch(fit, sample, torch.zeros(BATCH, dtype=torch.long), span, "cuda")
        q, z, foundations = predict(net, chunk, native, sr)
        target = chunk["target"].unbind(dim=1)
        residuals = [y - s for y, s in zip(target, foundations)]
        loss = torch.stack([prediction_loss(v, y) for v, y in zip(q, target)]).mean()
        aux = auxiliary(net, z, residuals, arm) if arm.weight else loss * 0
        stat = gradient_stats(loss, aux, tuple(net.condition.parameters())) if step == 1 or step % 25 == 0 or step == steps else {}
        optimizer.zero_grad(set_to_none=True)
        (loss + arm.weight * aux).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if not torch.isfinite(norm):
            raise FloatingPointError((eid, step))
        optimizer.step()
        selected.append(dict(training_step=step, prediction_loss=float(loss), cl_loss=float(aux),
                             total_gradient=float(norm), **stat))
    torch.cuda.synchronize()
    config = dict(arm=asdict(arm), seed=seed, stage=stage, steps=steps, span=span, held_out=held_out,
                  stage_grouped=True, training_time=time.monotonic() - elapsed, parameter_count=net.inference_count(),
                  training_parameter_count=sum(p.numel() for p in net.parameters()),
                  backbone_calls=native.calls-before if native is not None else 0)
    cols = list(dict.fromkeys(k for row in selected for k in row))
    with log.with_suffix(".partial").open("w", newline="") as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        writer.writerows(selected)
    log.with_suffix(".partial").replace(log)
    save_atomic(dict(config=config, weights={k:v.cpu() for k,v in net.state_dict().items()}), ck)
    print(eid, config["training_time"], selected[-1]["prediction_loss"], flush=True)
    return ck


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=100)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--stage", choices=["screen", "shared-screen", "closed"], default="shared-screen")
    cli.add_argument("--group", nargs="+")
    cli.add_argument("--variants", nargs="+")
    cli.add_argument("--held-out", type=int)
    cfg = cli.parse_args()
    for seed in cfg.seeds:
        prefix = "shared-" if cfg.stage == "shared-screen" else ""
        path = CACHE / f"{prefix}fit-B-{seed}.pt"
        while not path.exists():
            print("Waiting for frozen training inputs", path.name, flush=True)
            time.sleep(15)
        fit = torch.load(path, map_location="cpu")
        for arm in screen_arms():
            if cfg.group and arm.method not in cfg.group:
                continue
            if cfg.variants and arm.variant not in cfg.variants:
                continue
            train(arm, seed, cfg.stage, cfg.steps, fit, cfg.held_out)


if __name__ == "__main__":
    main()
