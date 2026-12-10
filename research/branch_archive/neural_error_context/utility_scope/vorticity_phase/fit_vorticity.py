"""Train all vorticity features on the same physical quadratic loss."""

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
from phase_data import load_phase
from readout_data import FIT, VALID, frozen_state
from train_clock import KnotReadout
from vorticity_condition import ARMS, HERE, feature_cache


SCOPES = ("all", "cylinder_low", "cylinder_high")


def data(roles, frozen):
    base = [load_phase(role, frozen) for role in roles]
    phase = [feature_cache(role, frozen) for role in roles]
    for old, new in zip(base, phase):
        assert old["meta"] == new["meta"]
    keys = ("full", "risk", "scale", "center_target", "center_gram")
    pack = {k: torch.cat([row[k] for row in base]).cuda() for k in keys}
    pack.update({k: torch.cat([row[k] for row in phase]).cuda() for k in ARMS[:-1]})
    pack["phase"] = base[0]["phase"].cuda()
    rows = pd.DataFrame([m for r in base for m in r["meta"]])
    rows["prior"] = pack["risk"].cpu().numpy()
    receipts = {r: {"centre": b["identity"], "phase": n["identity"]} for r, b, n in zip(roles, base, phase)}
    return pack, rows, receipts


def coefficients(net, base, extra, scale, knots):
    return net(torch.cat((base, extra), -1), scale, knots[None].expand(len(base), -1, -1, -1, -1))


def predicted(net, pack, rows, arm):
    base = pack["full"][rows]
    extra = pack["paired_phase" if arm == "zero_phase" else arm][rows]
    if arm == "zero_phase":
        extra = torch.zeros_like(extra)
    z = coefficients(net, base, extra, pack["scale"][rows], pack["phase"])
    q, r = z.unbind(-1)
    g0, g1, g2 = pack["center_gram"][rows].unbind(-1)
    energy = (g0 * q.square() + 2 * g1 * q * r + g2 * r.square()).mean((1, 2, 3))
    projection = (pack["center_target"][rows] * z).sum(-1).mean((1, 2, 3))
    return energy - 2 * projection, energy, z


@torch.no_grad()
def validate(net, pack, meta, ix, arm):
    net.eval()
    losses = []
    for batch in np.array_split(ix, max(1, int(np.ceil(len(ix) / 36)))):
        excess, _, _ = predicted(net, pack, batch, arm)
        losses.extend((pack["risk"][batch] + excess).cpu().tolist())
    return relative_energy(losses, meta.iloc[ix])


def fit(out, scope, seed, steps, training, validation):
    train, tm, ti = training
    val, vm, vi = validation
    train_ix, val_ix = retained(tm, scope), retained(vm, scope)
    weight = coverage_weights(tm, train_ix)
    folder = out / f"{scope}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    width = train["full"].shape[-1] + train["paired_phase"].shape[-1]
    for arm in ARMS:
        torch.manual_seed(seed)
        net = KnotReadout(width).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.0005)
        sampler = SampleWindows(tm, train_ix, seed)
        batches = hashlib.sha256()
        path = folder / f"{arm}.pt"
        best = math_inf = float("inf")
        trace = []
        for step in range(steps + 1):
            metrics = {"step": step}
            if step % 150 == 0 or step == steps:
                score = validate(net, val, vm, val_ix, arm)
                metrics["validation"] = score
                if score < best:
                    best, chosen = score, step
                    torch.save({"state": net.state_dict(), "width": width,
                                "params": sum(x.numel() for x in net.parameters())}, path)
            if step < steps:
                net.train()
                i = sampler.draw()
                batches.update(i.tobytes())
                excess, energy, z = predicted(net, train, i, arm)
                loss = (excess / weight[i]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
                opt.step()
                metrics.update(loss=float(loss.detach()), risk=float((excess + train["risk"][i]).mean()),
                               energy=float(energy.mean()), grad=float(grad),
                               coefficient=float(z.square().mean().sqrt()),
                               body_grad=float(net.body[0].weight.grad.norm()))
            trace.append(metrics)
        assert best < math_inf and trace[0]["coefficient"] == 0
        assert max(x["body_grad"] for x in trace[1:6]) > 0
        pd.DataFrame(trace).to_csv(path.with_name(f"{arm}_training.csv"), index=False)
        path.with_suffix(".json").write_text(json.dumps(dict(
            fitter=digest(Path(__file__)), architecture=digest(HERE.parent / "physical_clock" / "train_clock.py"),
            fit=ti, validation=vi, weights=digest(path), sampler=batches.hexdigest(),
            training_windows=len(train_ix), validation_windows=len(val_ix), arm=arm, scope=scope, seed=seed,
            selected_step=chosen, updates=steps, selection_value=best,
        ), indent=2) + "\n")
        print(scope, seed, arm, chosen, round(best, 8), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=("all", "cylinder_high"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    args = parser.parse_args()
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    tr, va = data(FIT, frozen), data(VALID, frozen)
    for scope in args.scopes:
        for seed in args.seeds:
            fit(args.output, scope, seed, args.steps, tr, va)
