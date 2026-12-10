"""Fit matched lead readouts with the exact complete-trajectory MSE."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_calibrator import coverage_weights
from fit_probe import SampleWindows, relative_energy, retained
from kinematics_data import device, digest
from lead_data import ARMS, HERE, cache, select_inputs
from lead_model import LeadState, rank
from readout_data import FIT, VALID, frozen_state


SCOPES = ("all", "cylinder_high", "cylinder_low")


def data(roles, frozen):
    chunks = [cache(r, frozen) for r in roles]
    keys = ("full", "pure", "local", "only", "scale", "risk", "target", "gram")
    pack = {k: torch.cat([p[k] for p in chunks]).cuda() for k in keys}
    frame = pd.DataFrame([r for c in chunks for r in c["meta"]]).assign(prior=pack["risk"].mean(1).cpu().numpy())
    return pack, frame, {k: v["identity"] for k, v in zip(roles, chunks)}


def forecast(net, pack, ids, arm, intervention=None):
    args = [pack[k][ids] for k in ("full", "pure", "local", "only")]
    context, local = select_inputs(*args, arm)
    z, hidden = net(context, local, pack["scale"][ids], rank(arm), intervention)
    w0, w1 = z.unbind(-1)
    g0, g1, g2 = pack["gram"][ids].unbind(-1)
    local_energy = w0.square() * g0 + 2 * w0 * w1 * g1 + w1.square() * g2
    pair = (pack["target"][ids] * z).sum(-1)
    return (local_energy - 2 * pair).mean((2, 3)), local_energy.mean((2, 3)), z, hidden


@torch.no_grad()
def validate(net, val, frame, ix, arm):
    net.eval()
    risks = []
    for batch in np.array_split(ix, int(np.ceil(len(ix) / 36))):
        ex, _, _, _ = forecast(net, val, batch, arm)
        risks.extend((val["risk"][batch] + ex).mean(1).cpu().tolist())
    return relative_energy(risks, frame.iloc[ix])


def run_one(folder, scope, seed, steps, training, validation, arms):
    train, tm, tr_identity = training
    val, vm, va_identity = validation
    ix, vx = retained(tm, scope), retained(vm, scope)
    scale = coverage_weights(tm, ix)
    folder.mkdir(exist_ok=True, parents=True)
    dims = [train[k].shape[-1] for k in ("full", "local")]
    for arm in arms:
        torch.manual_seed(seed)
        model = LeadState(*dims).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
        sampler = SampleWindows(tm, ix, seed)
        draws = hashlib.sha256()
        best, chosen = float("inf"), 0
        log = []
        path = folder / f"{arm}.pt"
        for step in range(steps + 1):
            row = dict(step=step)
            if step % 150 == 0 or step == steps:
                v = validate(model, val, vm, vx, arm)
                row["validation"] = v
                if v < best:
                    best, chosen = v, step
                    torch.save(dict(state=model.state_dict(), dims=dims,
                                    params=sum(p.numel() for p in model.parameters())), path)
            if step < steps:
                model.train()
                ids = sampler.draw()
                draws.update(ids.tobytes())
                ex, energy, z, hidden = forecast(model, train, ids, arm)
                loss = (ex.mean(1) / scale[ids]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                opt.step()
                with torch.no_grad():
                    risk = train["risk"][ids] + ex
                    row.update(loss=float(loss), risk=float(risk.mean()),
                               first=float(risk[:, 0].mean()), early=float(risk[:, :5].mean()),
                               late=float(risk[:, -5:].mean()), energy=float(energy.mean()),
                               state_variance=float(hidden.var(dim=-1, unbiased=False).mean()),
                               gradient=float(norm), transition_gradient=float(model.update.weight.grad.norm()),
                               coefficient=float(z.square().mean().sqrt()))
            log.append(row)
        assert np.isfinite(best) and log[0]["coefficient"] == 0.
        assert max(row["transition_gradient"] for row in log[1:6]) > 0.
        path.with_suffix(".json").write_text(json.dumps(dict(
            fitter=digest(Path(__file__)), model=digest(HERE / "lead_model.py"), weights=digest(path),
            arm=arm, scope=scope, seed=seed, steps=steps, selected=chosen, value=best,
            fit_windows=len(ix), val_windows=len(vx), sampler=draws.hexdigest(),
            fit=tr_identity, validation=va_identity,
        ), indent=2) + "\n")
        pd.DataFrame(log).to_csv(folder / f"{arm}_training.csv", index=False)
        print(scope, seed, arm, chosen, round(best, 8), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=("all", "cylinder_high"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    args = parser.parse_args()
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    train, val = data(FIT, frozen), data(VALID, frozen)
    for scope in args.scopes:
        for seed in args.seeds:
            run_one(args.output / f"{scope}_{seed}", scope, seed, args.steps, train, val, args.arms)
