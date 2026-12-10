"""Train and release single-issuance residual transport experiments."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import UNIT, coarse
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import DEPENDENCY, ROOT as PARENT, check_bundle, coefficients, get_bundle
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_transport import ARMS, StateTransport, optical_displacement, sampling_grid, support_transport
from train_prefix import configure

ROOT = PARENT / "state_transport"
STEPS = (240, 480)


def grids(data, arm):
    step = optical_displacement(coarse(data.common))
    factor = {"forward_state": 1, "forward_proposal": 1, "reverse_state": -1, "fixed_state": 0}[arm]
    return sampling_grid(factor * step)


@torch.inference_mode()
def issue(model, data, g, arm):
    return torch.cat([model(*data.select(ix, "observed_coords"), g[ix], arm)[0]
                      for ix in torch.arange(len(data)).split(8)])


def motion_rows(meta, data, fold, scope):
    estimate, diagnostics = support_transport(data.common)
    affected = estimate.norm(dim=1).mean((1, 2)).tolist()
    items = meta[["file", "group", "boundary", "rate"]].to_dict("records")
    return [dict(**rd, fold=fold, scope=scope, observed_displacement_cells=length, observed_lead=t,
                 forward=r[0][t-1], reverse=r[1][t-1], fixed=r[2][t-1])
            for rd, length, r in zip(items, affected, diagnostics.tolist()) for t in (1, 2)]


def fit(path, source, target, order, held, arm, seed, identity, smoke):
    if not smoke and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    torch.manual_seed(seed)
    net = StateTransport().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    g = grids(source, arm)
    validation_grids = [grids(d, arm) for _, d in held]
    trace, val = [], []
    start = perf_counter()
    for step, ix in enumerate(order, 1):
        delta, state, gate = net(*source.select(ix, "observed_coords"), g[ix], arm)
        point = source.anchor[ix] + delta
        err = (point - target[ix]).square()
        opt.zero_grad(set_to_none=True)
        (err.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        gradients = [layer.weight.grad.norm() for layer in
                     (net.current[0], net.support[0], net.proposal, net.gate, net.decode[-1])]
        if step == 1:
            assert torch.equal(point, source.anchor[ix]) and gradients[-1] > 0
        if step == 2:
            assert all(x > 0 for x in gradients)
        opt.step()
        diary = (err.mean(), err[:, :, 0].mean(), err[:, :, :5].mean(), err[:, :, -5:].mean(),
                 delta.square().mean(), state.var(), state[:, :, -1].var(), gate.mean(), norm, *gradients)
        trace.append([step, perf_counter()-start, *torch.stack(diary).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True, parents=True)
            torch.save(net.state_dict(), path / f"step{step}.pt")
            for j, (p, d) in enumerate(held):
                out = d.anchor + issue(net, d, validation_grids[j], arm)
                x = (out-p.data["y"]).square().mean((1, 3, 4))
                w = pd.DataFrame(x.cpu().numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                val.append([step, p.scope, w.mean(), w.iloc[0], w.iloc[:5].mean(), w.iloc[-5:].mean()])
    log = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5", "increment_energy",
                                       "state_variance", "terminal_state_variance", "mean_gate", "gradient",
                                       "current_grad", "support_grad", "state_grad", "gate_grad", "head_grad"))
    assert np.isfinite(log.to_numpy()).all()
    if not smoke:
        log.to_csv(path / "train.csv", index=False)
        pd.DataFrame(val, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False
        )
        save_receipt(path, "receipt.json", definition=identity, updates=len(order), arm=arm,
                     parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0,
                     new_confirmation_opened=0)


def restore(path, step):
    w = path / f"step{step}.pt"
    assert sha_file(w) == read_json(path / "receipt.json")["products"][w.name]
    net = StateTransport().cuda().eval()
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return net


def run(seed, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    out = ROOT / f"{seed}_480"
    register = out / "definition.json"
    names = ("fit_state_transport.py", "state_transport.py", "STATE_TRANSPORT.md",
             "fit_residual_coordinates.py", "residual_coordinates.py")
    identity = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    dependencies={str(p.relative_to(PARENT.parent)): sha_file(p/"receipt.json")
                                  for p in (ORDER, DUAL_RUN, DEPENDENCY, NATIVE_FITS, HISTORY_FITS)},
                    code={k: sha_file(PARENT / k) for k in names}, seed=seed, arms=list(ARMS), updates=480)
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
        if not register.exists():
            write(register, identity)
        assert read_json(register) == identity
    result, signed, observed, fits = [], [], [], {}
    for f in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(f)
        base, proxy = strategy("measured", f, 42, cutoff)
        models = [load(p / str(f) / "pair_mse", 960) for p in (NATIVE_FITS, HISTORY_FITS)]
        inverse, _ = coefficients(f)
        ids = matched_ids(matching, len(a.data["rows"]))["measured"]
        model_in = get_bundle(a, ids, archive, base, proxy, models, inverse, f)
        y = a.data["y"][ids]
        check_bundle(model_in, y, a.data["rows"].iloc[ids])
        order = read_json(ORDER / str(f) / "direct_moment" / "order.json")
        assert len(order) == 480
        if smoke:
            for arm in ARMS:
                fit(out, model_in, y, order[:5], [], arm, seed, None, True)
            print("All state branches have exact anchored starts and live gradients.", flush=True)
            return
        observed.extend(motion_rows(a.data["rows"].iloc[ids], model_in, f, "source"))
        seen = set(tensor_keys(a.data["x"][ids]))
        hold = []
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            x = get_bundle(p, slice(None), archive, base, proxy, models, inverse)
            hold.append((p, x))
            observed.extend(motion_rows(p.data["rows"], x, f, p.scope))
            for name, physical in (("source_inverse", x.anchor), ("native", p.data["refs"]["native"]),
                                   ("native_neural", x.native_expert), ("history_neural", x.history)):
                records(result, p, f, name, 0, seed, physical.cpu())
        hold_grids = {arm: [grids(x, arm) for _, x in hold] for arm in ARMS}
        for arm in ARMS:
            path = out / str(f) / arm
            fit(path, model_in, y, order, hold, arm, seed, sha_file(register), False)
            fits[f"{f}/{arm}"] = sha_file(path / "receipt.json")
            for k in STEPS:
                model = restore(path, k)
                for j, (p, x) in enumerate(hold):
                    d = issue(model, x, hold_grids[arm][j], arm)
                    u = x.anchor + d
                    records(result, p, f, arm, k, seed, u.cpu())
                    if k == 480:
                        signed_rows(signed, p, arm, "source_inverse", f, seed, k, u.cpu(), d.cpu())
            print(f"Fold {f} {arm}: state transport finished", flush=True)
    results = with_columns(pd.DataFrame(result))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not results.duplicated(key+["lead"]).any() and results.groupby(key).lead.nunique().eq(20).all()
    results.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(observed).to_csv(out / "observed_motion.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(signed).to_csv(out / "signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(register), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke)
