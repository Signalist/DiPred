"""Hold complete originals out while learning free residuals in matched coordinates."""

import argparse
from pathlib import Path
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
from fit_joint_risk import ROOT as PRIOR, DUAL_RUN, HISTORY_FITS, NATIVE_FITS, ORDER, by_rate, forecasts
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from paired_windows import paired_indices
from residual_coordinates import (ARMS, STEPS, CoordinateCorrector, in_frame, issue, make_bundle, to_world)
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
DEPENDENCY = PRIOR / "fits/42_960"


def coefficients(fold):
    rows = checked(DEPENDENCY, "source_coefficients.csv").query("fold==@fold")
    tables = []
    for col in ("inverse_weight", "weight"):
        values = {}
        for k in (1, 2):
            selected = rows[rows.rate.eq(k)].sort_values("lead")
            assert selected.lead.tolist() == list(range(1, 21))
            values[k] = torch.as_tensor(selected[col].to_numpy(), device="cuda", dtype=torch.float32).clamp(0, 1)
        tables.append(values)
    return tables


def get_bundle(panel, ids, archive, base, proxy, models, coeff, crossfit=None):
    proof = read_json(DUAL_RUN / "receipt.json")["fits"]
    profile, motion, d = forecasts(panel, ids, archive, base, proxy, models, crossfit, proof)
    x = panel.data["x"][ids]
    meta = panel.data["rows"].iloc[ids]
    rates = x.new_tensor(meta.rate.to_numpy())
    return make_bundle(x, rates, panel.data["refs"]["native"][ids], profile, motion, d, by_rate(meta, coeff))


def check_bundle(data, y, meta):
    quick, slow = paired_indices(meta)
    assert torch.equal(data.common[quick], data.common[slow])
    assert torch.equal(data.obs_axis[quick], data.obs_axis[slow])
    assert torch.equal(y[quick, :, 1::2], y[slow, :, :10])
    cols = (data.support, data.motion)
    torch.testing.assert_close(cols[0].norm(dim=2), cols[1].norm(dim=2), atol=2e-6, rtol=3e-5)
    axis = data.obs_axis[:2].expand_as(coarse(data.anchor[:2]))
    target = coarse((y - data.anchor)[:2])
    local = in_frame(target.unsqueeze(1), axis)
    torch.testing.assert_close(to_world(local, axis), target, rtol=3e-5, atol=1e-7)
    torch.testing.assert_close(local.square().sum(1), target.square().sum(1), rtol=3e-5, atol=1e-8)
    q = data.select(slice(0, 2), "observed_coords")
    assert q[0].shape[1:] == (23, 20, 8, 16) and q[1].shape[1:] == (18, 20, 8, 16)


def train(path, value, y, order, hold, arm, seed, definition, smoke):
    if not smoke and (path / "receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    torch.manual_seed(seed)
    model = CoordinateCorrector().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, val = [], []
    start = perf_counter()
    for step, ids in enumerate(order, 1):
        action, state = model(*value.select(ids, arm))
        issued = value.anchor[ids] + action
        err = (issued - y[ids]).square()
        opt.zero_grad(set_to_none=True)
        (err.mean() / UNIT ** 2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [p.weight.grad.norm() for p in (model.visible[0], model.support[0], model.mix[0], model.readout)]
        if step == 1:
            assert torch.equal(issued, value.anchor[ids]) and grads[-1] > 0
        if step == 2:
            assert grads[0] > 0 and grads[2] > 0
            if arm != "observed_empty":
                assert grads[1] > 0
        opt.step()
        stats = (err.mean(), err[:, :, 0].mean(), err[:, :, :5].mean(), err[:, :, -5:].mean(),
                 state.var(), action.square().mean(), norm, *grads)
        trace.append([step, perf_counter()-start, *torch.stack(stats).detach().cpu().tolist()])
        if step in STEPS and not smoke:
            path.mkdir(exist_ok=True, parents=True)
            torch.save(model.state_dict(), path / f"step{step}.pt")
            for panel, value_h in hold:
                f = value_h.anchor + issue(model, value_h, arm)
                r = (f - panel.data["y"]).square().mean((1, 3, 4))
                tab = pd.DataFrame(r.cpu().numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                val.append([step, panel.scope, tab.mean(), tab.iloc[0], tab.iloc[:5].mean(), tab.iloc[-5:].mean()])
    df = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                      "state_variance", "energy", "gradient", "query_grad",
                                      "outcome_grad", "mixer_grad", "decoder_grad"))
    assert np.isfinite(df.to_numpy()).all()
    if not smoke:
        df.to_csv(path / "train.csv", index=False)
        pd.DataFrame(val, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False
        )
        save_receipt(path, "receipt.json", definition=definition, arm=arm, updates=len(order),
                     sample_indices=sum(map(len, order)), parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)


def restore(path, checkpoint):
    file = path / f"step{checkpoint}.pt"
    assert sha_file(file) == read_json(path / "receipt.json")["products"][file.name]
    model = CoordinateCorrector().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


def run(seed, steps, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    output = ROOT / "fits" / f"{seed}_{steps}"
    file = output / "definition.json"
    components = ("fit_residual_coordinates.py", "residual_coordinates.py", "PROTOCOL.md")
    ident = dict(source=bank.provenance, native=sha_file(RECORD / "receipt.json"),
                 code={f: sha_file(ROOT / f) for f in components},
                 dependencies={str(p.relative_to(ROOT.parent)): sha_file(p/"receipt.json")
                               for p in (ORDER, DUAL_RUN, DEPENDENCY, NATIVE_FITS, HISTORY_FITS)},
                 seed=seed, steps=steps, arms=list(ARMS), center="source_infit_inverse_mse_from_oof_experts")
    if not smoke:
        output.mkdir(exist_ok=True, parents=True)
        if not file.exists():
            write(file, ident)
        assert read_json(file) == ident
    allrows, energy, fits = [], [], {}
    for fold in range(len(FOLDS)):
        p, _, held, matches, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        runs = (NATIVE_FITS, HISTORY_FITS)
        paths = [r / str(fold) / "pair_mse" for r in runs]
        for path, group in zip(paths, runs):
            assert sha_file(path / "receipt.json") == read_json(group / "receipt.json")["fits"][f"{fold}/pair_mse"]
        models = tuple(load(r, 960) for r in paths)
        inverse, lead = coefficients(fold)
        take = matched_ids(matches, len(p.data["rows"]))["measured"]
        y = p.data["y"][take]
        src = get_bundle(p, take, archive, base, proxy, models, inverse, fold)
        check_bundle(src, y, p.data["rows"].iloc[take])
        order = read_json(ORDER / str(fold) / "direct_moment" / "order.json")
        order = (order + order)[:steps]
        if smoke:
            for arm in ARMS:
                train(output, src, y, order[:8], [], arm, seed, None, True)
            print("Common clocks, rotation norm, anchor and gradient verified for all seven arms.", flush=True)
            return
        write(output / f"order_{fold}.json", order)
        seen = set(tensor_keys(p.data["x"][take]))
        hold = []
        for panel in held:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            test = get_bundle(panel, slice(None), archive, base, proxy, models, inverse)
            check_bundle(test, panel.data["y"], panel.data["rows"])
            hold.append((panel, test))
            records(allrows, panel, fold, "source_inverse", 0, seed, test.anchor.cpu())
            other = test.native_expert + by_rate(panel.data["rows"], lead) * test.directions
            for name, field in (("source_lead_blend", other), ("native", panel.data["refs"]["native"]),
                                ("native_neural", test.native_expert), ("history_neural", test.history)):
                records(allrows, panel, fold, name, 0, seed, field.cpu())
        for arm in ARMS:
            path = output / str(fold) / arm
            train(path, src, y, order, hold, arm, seed, sha_file(file), False)
            fits[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in (k for k in STEPS if k <= steps):
                net = restore(path, step)
                for panel, test in hold:
                    action = issue(net, test, arm)
                    field = test.anchor + action
                    records(allrows, panel, fold, arm, step, seed, field.cpu())
                    if step == steps:
                        signed_rows(energy, panel, arm, "source_inverse", fold, seed, step, field.cpu(), action.cpu())
            print(f"Fold {fold} seed {seed} {arm} complete ({steps} updates).", flush=True)
    rows = with_columns(pd.DataFrame(allrows))
    key = ["scope", "file", "boundary", "rate", "arm", "checkpoint", "seed"]
    assert not rows.duplicated(key + ["lead"]).any() and rows.groupby(key).lead.nunique().eq(20).all()
    rows.to_csv(output / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(energy).to_csv(output / "signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(output, "receipt.json", definition=sha_file(file), fits=fits, updates=len(fits) * steps,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(7, 42, 109), default=42)
    cli.add_argument("--steps", type=int, choices=STEPS, default=960)
    cli.add_argument("--smoke", action="store_true")
    config = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(config.seed, config.steps, config.smoke)
