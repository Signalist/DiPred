"""Compare genuine forecast combinations with matched nonlinear full-field prediction."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from crossfit_native_coefficients import divided, schedule, xpart
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS, strategy
from fit_forecast_stress import direct, source_point
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT as PRIOR, fit as fit_original, load, observed_motion
from fit_patch import clocks
from fit_response_reliability import assemble
from fit_zero_native_pair import strict_inputs
from hidden_cache import RECORD, HiddenArchive, tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure
from two_forecast_operator import TwoForecasts, orthogonal, predict_two, profile_for_two

ROOT = Path(__file__).resolve().parent / "two_forecasts"
ARMS = ("signed_mix", "motion_mix", "free_vector")
STEPS = (240, 480, 960)


def history_profile(panel, ids, proxy):
    x, rate = clocks(panel, ids)
    return strict_inputs(x, panel.data["refs"][HISTORY][ids], rate, proxy)


def nested_history(folder, profile, y, meta, identity, fold):
    point = torch.full_like(y, torch.nan)
    receipts = {}
    for k, groups in enumerate(divided(meta)):
        reserved = meta.group.isin(groups).to_numpy()
        source, held = np.flatnonzero(~reserved).tolist(), np.flatnonzero(reserved).tolist()
        assert set(meta.iloc[source].file).isdisjoint(meta.iloc[held].file)
        train = xpart(profile, source)
        roster = meta.iloc[source].reset_index(drop=True)
        draws = schedule(roster, 117 + fold * 17 + k)
        out = folder / f"history_{k}"
        fit_original(out, (train, train), y[source], roster, draws, [], 117 + fold * 17 + k,
                     "pair_mse", identity, False)
        point[held] = direct(load(out, 960), xpart(profile, held))
        receipts[f"{fold}/history_{k}"] = sha_file(out / "receipt.json")
    assert point.isfinite().all()
    return point, receipts


@torch.no_grad()
def data_profile(panel, ids, profile, a, h):
    x, rates = clocks(panel, ids)
    b = panel.data["refs"]["native"][ids]
    p = profile_for_two(profile, x, rates, a, h, b)
    return p, observed_motion(panel, ids, p), h - a


def source_weight(meta, p, y, d):
    scale = d.new_tensor(1 / meta.file.map(meta.file.value_counts()).to_numpy())[:, None]
    z = y - p.anchor + .5 * d
    cross = (z * d).mean((1, 3, 4)) * scale
    energy = d.square().mean((1, 3, 4)) * scale
    rates = meta.rate.to_numpy()
    return {i: cross[rates == i].sum(0) / energy[rates == i].sum(0).clamp_min(1e-12) for i in (1, 2)}


def train(out, p, d, y, batches, held, seed, arm, identity, smoke):
    if not smoke and (out / "receipt.json").exists():
        assert verify(out)["definition"] == identity
        return
    torch.manual_seed(seed)
    net = TwoForecasts().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    stats, val = [], []
    if not smoke:
        out.mkdir(exist_ok=True, parents=True)
    for step, ix in enumerate(batches, 1):
        point, state, gain, mix, extra = net.fields(p, d, ix, arm)
        e = (point - y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (e.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        grads = [v.weight.grad.norm() for v in (net.visible[0], net.content[0], net.state[0], net.decode[-1])]
        if step == 1:
            assert torch.equal(point, p.anchor[ix]) and grads[-1] > 0
        if step == 2:
            assert min(grads) > 0
        opt.step()
        trace = (e.mean(), e[:, :, 0].mean(), e[:, :, :5].mean(), e[:, :, -5:].mean(), gain.abs().mean(),
                 mix.square().mean(), extra.square().mean(), state.var(), norm, *grads)
        stats.append([step, perf_counter() - start, *torch.stack(trace).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            torch.save(net.state_dict(), out / f"step{step}.pt")
            for case, signed, motion, direction, *_ in held:
                issued = predict_two(net, motion if arm == "motion_mix" else signed, direction, arm)[0]
                rr = (issued - case.data["y"]).square().mean((1, 3, 4))
                r = pd.DataFrame(rr.cpu().numpy()).groupby(case.data["rows"].file.to_numpy()).mean().mean()
                val.append([step, case.scope, r.mean(), r.iloc[0], r.iloc[:5].mean(), r.iloc[-5:].mean()])
    log = pd.DataFrame(stats, columns=("step", "seconds", "mse", "first", "early5", "late5", "mean_abs_gain",
                                      "mix_energy", "extra_energy", "state_var", "gradient",
                                      "current_grad", "support_grad", "state_grad", "decoder_grad"))
    assert np.isfinite(log.to_numpy()).all()
    if not smoke:
        log.to_csv(out / "train.csv", index=False)
        pd.DataFrame(val, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            out / "validation.csv", index=False
        )
        save_receipt(out, "receipt.json", definition=identity, arm=arm, updates=len(batches),
                     sample_indices=sum(map(len, batches)), parameters=sum(p.numel() for p in net.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)


def restore(path, step):
    w = path / f"step{step}.pt"
    assert sha_file(w) == read_json(path / "receipt.json")["products"][w.name]
    net = TwoForecasts().cuda().eval()
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    return net


def run(seed, budget, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    old = PRIOR / "fits" / "measured_42"
    only = PRIOR / "strict_zero_native"
    source_order = FITS / "measured_prefix_42_480"
    root = ROOT / f"{seed}_{budget}"
    definition = root / "definition.json"
    files = ("TWO_FORECASTS.md", "two_forecast_operator.py", "fit_two_forecasts.py", "fit_forecast_stress.py",
             "forecast_stress.py")
    identity = dict(data=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                    native_expert=sha_file(old / "receipt.json"), history_expert=sha_file(only / "receipt.json"),
                    source_order=sha_file(source_order / "receipt.json"),
                    code={v: sha_file(ROOT.parent / v) for v in files},
                    seed=seed, budget=budget, arms=list(ARMS))
    if not smoke:
        root.mkdir(exist_ok=True, parents=True)
        if not definition.exists():
            write(definition, identity)
        assert read_json(definition) == identity
    raw, actions, coefficients, receipts = [], [], [], {}
    for fold in range(len(FOLDS)):
        a, _, targets, matching, _, cutoff, *_ = bank.fold(fold)
        ix = matched_ids(matching, len(a.data["rows"]))["measured"]
        meta = a.data["rows"].iloc[ix]
        base, proxy = strategy("measured", fold, 42, cutoff)
        z = assemble(a, ix, archive, base, proxy)
        h = history_profile(a, ix, proxy)
        first = load(old / str(fold) / "pair_mse", 960)
        second = load(only / str(fold) / "pair_mse", 960)
        y = a.data["y"][ix]
        out = root / str(fold)
        if smoke:
            point, past = direct(first, z), direct(second, h)
        else:
            point = source_point(z, meta, fold, first, "measured")
            past, lower = nested_history(out, h, y, meta, sha_file(definition), fold)
            receipts.update(lower)
        p, m, d = data_profile(a, ix, z, point, past)
        coef = source_weight(meta, p, y, d)
        coefficients.extend(dict(fold=fold, rate=rate, lead=k, weight=c)
                            for rate, v in coef.items() for k, c in enumerate(v.tolist(), 1))
        order = read_json(source_order / str(fold) / "direct_moment" / "order.json")
        batches = (order + order)[:budget]
        if smoke:
            field = orthogonal(y - p.anchor, d)
            inner = F.avg_pool3d((field * d).sum(1, keepdim=True), (1, 4, 4))
            assert inner.abs().max() < 1e-8
            for arm in ARMS:
                train(out, m if arm == "motion_mix" else p, d, y, batches[:10], [], seed, arm, None, True)
            print("Midpoint initialization, live gradients, and local orthogonality verified.", flush=True)
            return
        held = []
        seen = set(tensor_keys(a.data["x"][ix]))
        for case in targets:
            assert seen.isdisjoint(tensor_keys(case.data["x"]))
            s = slice(None)
            z2 = assemble(case, s, archive, base, proxy)
            u = direct(first, z2)
            v = direct(second, history_profile(case, s, proxy))
            proper, motion, difference = data_profile(case, s, z2, u, v)
            rate = case.data["rows"].rate.to_numpy()
            w = torch.stack([coef[j] for j in rate]).clamp(0, 1)[:, None, :, None, None]
            held.append((case, proper, motion, difference))
            for name, issued in (("native_neural", u), ("history_neural", v), ("average", proper.anchor),
                                 ("source_lead_blend", u + w * difference), ("native", case.data["refs"]["native"])):
                records(raw, case, fold, name, 0, seed, issued.cpu())
        for arm in ARMS:
            dest = out / arm
            train(dest, m if arm == "motion_mix" else p, d, y, batches, held, seed, arm, sha_file(definition), False)
            receipts[f"{fold}/{arm}"] = sha_file(dest / "receipt.json")
            for step in (k for k in STEPS if k <= budget):
                net = restore(dest, step)
                for case, proper, motion, difference in held:
                    current = motion if arm == "motion_mix" else proper
                    issued, _, _, mix, extra = predict_two(net, current, difference, arm)
                    records(raw, case, fold, arm, step, seed, issued.cpu())
                    if step == budget:
                        for name, action in (("mix", mix), ("free", extra), ("total", mix + extra)):
                            signed_rows(actions, case, arm, name, fold, seed, step,
                                        (current.anchor + action).cpu(), action.cpu())
            print(f"Original fold {fold}: {arm} finished.", flush=True)
    table = with_columns(pd.DataFrame(raw))
    key = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not table.duplicated(key + ["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(root / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(actions).to_csv(root / "signed_utility.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(coefficients).to_csv(root / "source_lead_weights.csv", index=False)
    save_receipt(root, "receipt.json", definition=sha_file(definition), fits=receipts,
                 updates=sum(read_json(root / k / "receipt.json")["updates"] for k in receipts),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--steps", choices=STEPS, type=int, default=960)
    cli.add_argument("--smoke", action="store_true")
    a = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(a.seed, a.steps, a.smoke)
