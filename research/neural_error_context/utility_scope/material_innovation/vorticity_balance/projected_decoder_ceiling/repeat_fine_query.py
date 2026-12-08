"""Repeat the registered grid comparison at matched initialization seeds and budgets."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from actual_transfer_model import ActualPredictorReadout, index_tensor
from data_band import MatchedWindows
from episode_model import UNIT
from fine_query import ARMS as FINE, design
from fit_actual_predictors import input_bundle, paired_program
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS, ORDER
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_predictor_span import issued, predict, restore
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
SHELF = ROOT / "repeated"
ARMS = ("inverse_span", *FINE)


def train(path, fields, y, batches, held, seed, steps, definition):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"] == definition
        return
    path.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    model = ActualPredictorReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    start = perf_counter()
    trace, validation = [], []
    for step, (indices, _, _) in enumerate(batches, 1):
        ix = index_tensor(indices, y.device)
        value, delta, state = issued(model, fields, ix, torch.zeros_like(ix), "inverse_span")
        error = (value-y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        grad = [block.weight.grad.norm() for block in (model.query[0], model.past[0], model.readout)]
        if step == 1:
            assert torch.equal(value, fields.centers[ix, 0]) and grad[-1] > 0
        if step == 2:
            assert min(grad) > 0
        opt.step()
        terms = (error.mean(), error[:,:,0].mean(), error[:,:,:5].mean(), error[:,:,-5:].mean(),
                 delta.square().mean(), state.var(), norm, *grad)
        trace.append([step, perf_counter()-start, *torch.stack(terms).detach().cpu().tolist()])
        if step in steps:
            torch.save(model.state_dict(), path/f"step{step}.pt")
            for panel, packed in held:
                predicted = predict(model, packed, 0, "inverse_span")[0]
                err = (predicted-panel.data["y"]).square().mean((1,3,4)).cpu().numpy()
                mean = pd.DataFrame(err).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step, panel.scope, mean.mean(), mean.iloc[0], mean.iloc[:5].mean(), mean.iloc[-5:].mean()])
    log = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5", "action_energy",
                                      "state_variance", "gradient", "query_grad", "support_grad", "head_grad"))
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(path/"train.csv", index=False)
    pd.DataFrame(validation, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
        path/"validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=definition, seed=seed, updates=len(batches),
                 parameters=sum(p.numel() for p in model.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def run(seed, budget):
    bank, archive = MatchedWindows(), HiddenArchive()
    path = SHELF / f"{seed}_{budget}"
    path.mkdir(exist_ok=True, parents=True)
    definition = path / "definition.json"
    steps = tuple(step for step in (240,480,960) if step <= budget)
    names = ("REPEAT.md", "fine_query.py", "repeat_fine_query.py")
    ident = dict(source=bank.provenance, native=sha_file(RECORD/"receipt.json"),
                 definitions={str((ROOT/n).relative_to(ROOT.parent)):sha_file(ROOT/n) for n in names},
                 initial_definition=sha_file(ROOT/"fine_fit"/"definition.json"),
                 seed=seed, arms=list(ARMS), budget=budget, steps=list(steps))
    if not definition.exists():
        write(definition, ident)
    assert read_json(definition) == ident
    output, terms, fits = [], [], {}
    for fold in range(len(FOLDS)):
        source, _, targets, match, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured", fold, 42, cutoff)
        experts = [load(location/str(fold)/"pair_mse", 960) for location in (NATIVE_FITS, HISTORY_FITS)]
        mix = coefficients(fold)
        selected = matched_ids(match, len(source.data["rows"]))["measured"]
        inputs = input_bundle(source, selected, archive, base, proxy, experts, mix, fold)
        examples = {"inverse_span": inputs, **design(inputs, verify=True)}
        meta = source.data["rows"].iloc[selected]
        y = source.data["y"][selected]
        schedule = read_json(ORDER/str(fold)/"direct_moment"/"order.json")
        batches = paired_program(meta, (schedule*2)[:budget])
        assert len(batches) == budget
        seen = set(tensor_keys(source.data["x"][selected]))
        held = {arm: [] for arm in ARMS}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            legal = input_bundle(panel, slice(None), archive, base, proxy, experts, mix)
            records(output, panel, fold, "frozen", 0, seed, legal.centers[:,0].cpu())
            for arm, context in {"inverse_span":legal, **design(legal)}.items():
                held[arm].append((panel, context))
        for arm in ARMS:
            out = path/str(fold)/arm
            train(out, examples[arm], y, batches, held[arm], seed, steps, sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(out/"receipt.json")
            for step in steps:
                model = restore(out, step)
                for panel, context in held[arm]:
                    point, delta = predict(model, context, 0, "inverse_span")
                    records(output, panel, fold, arm, step, seed, point.cpu())
                    if step in (480, budget):
                        signed_rows(terms, panel, arm, "source_inverse", fold, seed, step, point.cpu(), delta.cpu())
            print(f"Seed {seed} fold {fold} {arm}: {budget} updates complete", flush=True)
    lead = with_columns(pd.DataFrame(output))
    keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not lead.duplicated(keys+["lead"]).any() and lead.groupby(keys).lead.nunique().eq(20).all()
    lead.to_csv(path/"physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(terms).to_csv(path/"signed_utility.csv.gz", index=False, compression=GZIP)
    save_receipt(path, "receipt.json", definition=sha_file(definition), fits=fits, updates=budget*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42,7,109), required=True)
    cli.add_argument("--steps", type=int, choices=(480,960), default=480)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.steps)
