"""Fit private-state and matched direct readouts using frozen cross-fit DiPred outputs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from fit_horizon_state import ROOT as PREVIOUS, add_rows, fixed_forecast, open_cache, save_receipt, verify
from fit_measured_scope import STEPS, with_columns
from fit_signed_state import inputs
from frame_reference import rate_id
from initial_inputs import KEYS, fields, fold, observed, sources
from local_context_operator import SCALE
from private_state import MODES, PrivateState, features
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"
BLOCKED = "recurrent_stop"
ARMS = (*MODES, BLOCKED)


def pack(part, bank, reference, initial):
    return features(part, observed(part, bank), initial, reference, rate_id(part, reference))


def forward(model, items, arm, reset=False):
    mode = arm if arm != BLOCKED else "recurrent_seed"
    return model(*items, mode=mode, reset=reset, stop=arm == BLOCKED)


def train(folder, data, base, truth, order, arm, seed, binding, smoke=False):
    if not smoke and (folder / "receipt.json").exists():
        received = verify(folder)
        assert received["definition"] == binding and read_json(folder / "order.json") == order
        return

    torch.manual_seed(seed)
    net = PrivateState().cuda()
    ordinary = [p for name, p in net.named_parameters() if name != "coefficients"]
    opt = torch.optim.AdamW([dict(params=ordinary), dict(params=[net.coefficients], lr=.008)],
                            lr=.00055, weight_decay=.001)
    log = []
    start = perf_counter()
    for j, ix in enumerate(order, 1):
        change, state, dependence = forward(net, tuple(v[ix] for v in data), arm)
        forecast = base[ix] + change
        if j == 1:
            assert torch.equal(forecast, base[ix]) and state.var() > 0
        if j in (2, 160, 480):
            assert torch.equal(forecast[:, :, 0], base[ix, :, 0])
        mse = ((forecast-truth[ix])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        mse.mean().backward()
        gradient = nn.utils.clip_grad_norm_(net.parameters(), .8)
        initialization = net.initialize[0].weight.grad.norm()
        update = net.update.weight.grad.norm()
        state_readout = net.read[-1].weight.grad.norm()
        if j == 2:
            assert initialization > 0 and update > 0 and state_readout > 0
        opt.step()
        values = (mse.mean(), mse[:, :, 0].mean(), mse[:, :, :5].mean(), mse[:, :, -5:].mean(),
                  change.square().mean(), dependence.square().mean(), state.var(), gradient, initialization,
                  update, state_readout, net.coefficients.grad.norm())
        log.append([j, *torch.stack(values).detach().cpu().tolist()])
        if not smoke and j in STEPS:
            torch.save(net.state_dict(), folder / f"step{j}.pt")
    assert np.isfinite(log).all()
    if smoke:
        return
    names = ["step", "mse", "first", "early5", "late5", "change_energy", "state_output_energy",
             "state_variance", "gradient", "init_gradient", "transition_gradient", "state_read_gradient",
             "axes_gradient"]
    pd.DataFrame(log, columns=names).to_csv(folder / "train.csv", index=False)
    write(folder / "order.json", order)
    save_receipt(folder, "receipt.json", definition=binding, arm=arm, updates=len(order),
                 parameters=sum(p.numel() for p in net.parameters()), wall_s=perf_counter() - start)


def load(folder, step):
    weights = folder / f"step{step}.pt"
    assert sha_file(weights) == read_json(folder / "receipt.json")["products"][weights.name]
    model = PrivateState().cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def predict(model, data, mode, extra=False):
    predictions, diagnostics = [], []
    for batch in zip(*(x.split(8) for x in data)):
        d, state, dependent = forward(model, batch, mode)
        predictions.append(d.cpu())
        if extra:
            reset, _, _ = forward(model, batch, mode, reset=True)
            diagnostics.append((reset.cpu(), dependent.cpu(), state.square().mean((1, 3, 4)).cpu()))
    if extra:
        return torch.cat(predictions), tuple(torch.cat(v) for v in zip(*diagnostics))
    return torch.cat(predictions), None


def run(seed, arms, tag, smoke):
    panels, held_groups, middle, provenance = sources()
    bank = fields((*panels.values(), middle))
    frozen = open_cache()
    out = OUT / tag / str(seed)
    definition = out / "definition.json"
    settings = dict(code=sha_file(__file__), model=sha_file(ROOT / "private_state.py"),
                    protocol=sha_file(ROOT / "PROTOCOL.md"), extensions=sha_file(PREVIOUS / "horizon_state.py"),
                    nested=sha_file(PREVIOUS.parent / "measured_initial_state/nested_seed/receipt.json"),
                    data=provenance, seed=seed, arms=list(arms), checkpoints=list(STEPS))
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not definition.exists():
            write(definition, settings)
        assert read_json(definition) == settings
    rows, effects, fits = [], [], {}
    for f, held in enumerate(held_groups):
        older, added, source, panel, legal, ids, scope = fold(panels, held, middle, f)
        state = frozen["folds"][f]
        assert state["train_rows"] == source["rows"][KEYS].to_dict("records")
        assert state["outer_rows"] == legal["rows"][KEYS].to_dict("records") and state["scope"] == scope
        d, w, z, v = (state[k].cuda() for k in ("primary_train", "primary_outer", "seed_train", "seed_outer"))
        train_data = pack(source, bank, d, z)
        order = draws(older, added, f, seed)
        base = fixed_forecast(d, z)
        if smoke:
            for arm in arms:
                train(out, train_data, base, source["y"], order[:5], arm, seed, None, smoke=True)
                print("actual observation and gradient check passed", seed, f, arm, flush=True)
            return
        test_data = pack(legal, bank, w, v)
        point = fixed_forecast(w, v).cpu()
        actual = inputs(panel, ids)
        add_rows(rows, actual, [("seed_only", 0, point), ("fixed_motion", 0, w)], scope, seed, f)
        for arm in arms:
            key = f"{f}/{arm}"
            directory = out / key
            directory.mkdir(parents=True, exist_ok=True)
            train(directory, train_data, base, source["y"], order, arm, seed, sha_file(definition))
            fits[key] = sha_file(directory / "receipt.json")
            for step in STEPS:
                inspect = step == STEPS[-1] and arm == "recurrent_seed"
                change, detail = predict(load(directory, step), test_data, arm, extra=inspect)
                forecast = point + change
                assert torch.equal(forecast[:, :, 0], point[:, :, 0])
                add_rows(rows, actual, [(arm, step, forecast)], scope, seed, f)
                if not inspect:
                    continue
                reset, contribution, state_energy = detail
                full = torch.cat((torch.zeros_like(change[:, :, :1]), contribution), dim=2)
                removed = forecast - full
                add_rows(rows, actual, [(arm+"_reset", step, point+reset), (arm+"_erased", step, removed)],
                         scope, seed, f)
                before = actual.target - removed
                energy = full.square().mean((1, 3, 4))
                dot = (2*before*full).mean((1, 3, 4))
                terms = torch.stack((energy, dot, before.square().mean((1, 3, 4)),
                                     torch.cat((torch.zeros_like(state_energy[:, :1]), state_energy), dim=1)), dim=-1)
                effects.extend(dict(scope=scope, fold=f, **identity, lead=j,
                                    state_energy=s, physical_energy=e, dot=p, mse_removed=b)
                               for identity, traj in zip(state["outer_rows"], terms.tolist())
                               for j, (e, p, b, s) in enumerate(traj, 1))
            print(seed, f, arm, "fit and held-out prediction completed", flush=True)
    raw = with_columns(pd.DataFrame(rows))
    keys = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    if effects:
        pd.DataFrame(effects).to_csv(out / "state_components.csv", index=False)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=fits, updates=len(fits)*STEPS[-1],
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    parser.add_argument("--tag", choices=("main", "credit"), default="main")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=MODES)
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    run(opts.seed, opts.arms, opts.tag, opts.smoke)
