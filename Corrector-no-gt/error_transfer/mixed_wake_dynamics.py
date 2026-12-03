"""Transfer measured wake dynamics without supervising its domain-specific window mean."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .mixed_wake_supervision import (ARCHITECTURES, FRAMES, LEADS, R, STEPS, WakeSource, draw_pairs,
                                     initial_models)

TAG = "mixed_wake_dynamics"


def paths(seed, architecture):
    token = f"{TAG}_{seed}_{architecture}"
    return ROOT / "weights" / f"{token}.pt", ROOT / "weights" / f"{token}_resume.pt", R / f"{token}_curve.csv"


def temporal_external(error, slot):
    wing = error.square().mean((1, 2, 3, 4))
    wake_error = error[slot] - error[slot].mean(1, keepdim=True)
    wave = wake_error.square().mean()
    # Match the gradient norm with respect to the normalized velocity, retaining
    # only its temporal component for the external sample.
    weight = (wing[slot].detach() / wave.detach().clamp_min(1.e-12)).sqrt()
    return torch.cat((wing[:slot], (weight * wave).view(1), wing[slot+1:])).mean()


def audit(seed):
    rng = torch.Generator().manual_seed(seed)
    e = torch.randn(4, 2, 20, 2, 3, dtype=torch.float64, generator=rng).requires_grad_()
    grad, = torch.autograd.grad(temporal_external(e, 1), (e,))
    all_grad, = torch.autograd.grad(e.square().mean(), (e,))
    torch.testing.assert_close(grad[[0, 2, 3]], all_grad[[0, 2, 3]], rtol=0, atol=1.e-14)
    torch.testing.assert_close(grad[1].mean(1), torch.zeros_like(grad[1, :, 0]), rtol=0, atol=1.e-14)
    torch.testing.assert_close(grad[1].norm(), all_grad[1].norm(), rtol=0, atol=1.e-14)
    values = dict(wing_gradient_identical=True, external_gradient_norm=float(grad[1].norm()),
                  full_gradient_norm=float(all_grad[1].norm()),
                  external_time_mean_gradient_max=float(grad[1].mean(1).abs().max()))
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(values, indent=2) + "\n")


def train(native, source, wake, dev, plan, fingerprint, seed, architecture):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent = initial_models(native, f"{architecture}_mixed", seed)
    config = dict(seed=seed, arm=architecture, parent=parent, steps=STEPS, unroll=LEADS,
                  params=sum(p.numel() for p in model.parameters()), source_manifest=fingerprint,
                  backbone=sha(CHECKPOINT), code=sha(Path(__file__)),
                  shared_source_code=sha(Path(__file__).with_name("mixed_wake_supervision.py")))
    release, resume, curve_file = paths(seed, architecture)
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=1.e-5)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00003)
    offset, calls, seconds, curve = 0, 0, 0., []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["config"] == config
        offset, calls, seconds, curve = (state[key] for key in ("step", "calls", "seconds", "curve"))
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        model.load_state_dict(state["model"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    cases = dev.cases(200, "dev")
    recent = []
    clock = perf_counter()
    model.train()
    for step, (wing, burn, slot, sample) in enumerate(plan[offset:], offset + 1):
        horizon = FRAMES * (burn + LEADS)
        others = source.load(wing[:slot] + wing[slot+1:], horizon)
        truth = torch.cat((others[:slot], wake.load([sample], horizon), others[slot:]))
        history = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(history)
        with torch.no_grad():
            for j in range(burn):
                raw, a, b = model.issue(native, ctx, history, FRAMES * j)
                history = (raw + a + b).contiguous()
        opt.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn, burn+LEADS):
            raw, a, b = model.issue(native, ctx, history, FRAMES * j)
            history = (raw + a + b).contiguous()
            truth_j = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(temporal_external((history-truth_j)/ctx[1], slot))
        loss = torch.stack(terms).mean()
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        lr.step()
        calls += 4 * len(wing) * (burn + LEADS)
        recent.append(torch.stack((loss.detach(), gradient.detach())))
        if step % 80 == 0:
            seconds += perf_counter() - clock
            model.eval()
            wing_metrics = validation(model, native, dev, cases)
            wake_metrics = validation(model, native, wake, wake.later())
            model.train()
            values = torch.stack(recent).mean(0).tolist()
            recent.clear()
            row = dict(step=step, calls=calls, external_calls=calls//4, **wing_metrics,
                       **{f"wake_{key}": value for key, value in wake_metrics.items()},
                       train_loss=values[0], train_gradient=values[1])
            curve.append(row)
            weights = dict(config=config, model=model.state_dict(), step=step, calls=calls)
            atomic_save(weights, release)
            atomic_save(dict(**weights, optimizer=opt.state_dict(), scheduler=lr.state_dict(),
                             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                             seconds=seconds, curve=curve), resume)
            pd.DataFrame(curve).to_csv(curve_file, index=False)
            print(seed, architecture, row, flush=True)
            clock = perf_counter()


def load(native, seed, architecture):
    model, parent = initial_models(native, f"{architecture}_mixed", seed)
    release, resume, _ = paths(seed, architecture)
    ck = torch.load(release, map_location="cpu", weights_only=False)
    state = torch.load(resume, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    assert state["config"] == cfg and ck["step"] == state["step"] == STEPS and cfg["parent"] == parent
    assert cfg["backbone"] == sha(CHECKPOINT) and cfg["code"] == sha(Path(__file__))
    assert cfg["source_manifest"] == sha(R / f"mixed_wake_supervision_{seed}_source_manifest.csv")
    assert cfg["shared_source_code"] == sha(Path(__file__).with_name("mixed_wake_supervision.py"))
    model.load_state_dict(ck["model"])
    return model.eval(), dict(arm=architecture, seed=seed, sha256=sha(release), resume_sha256=sha(resume),
                              bytes=release.stat().st_size, params=cfg["params"], calls=ck["calls"],
                              schedule=cfg["source_manifest"], external_calls=ck["calls"]//4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    args = p.parse_args()
    audit(args.seed)
    native = Native()
    source, wake, dev = Episodes("dipred", "fit"), WakeSource(), Episodes("dipred", "dev")
    pairs, identity = draw_pairs(source, wake, args.seed)
    for architecture in args.architectures:
        train(native, source, wake, dev, pairs, identity, args.seed, architecture)
