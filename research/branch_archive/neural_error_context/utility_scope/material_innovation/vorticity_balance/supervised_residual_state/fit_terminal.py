"""Fit matched single-trajectory internal probes and preserve the residual diagnostics."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from actual_transfer_model import common_observed
from data_band import MatchedWindows
from episode_model import UNIT
from fit_conditioned import metadata
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_supervised import ROOT, fixed_probe, state_rows, targets
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from terminal_state import ARMS, TerminalState, choices, infer
from train_prefix import configure

OUT = ROOT / "terminal"


def assign_donors(meta):
    result = np.full(len(meta), -1, dtype=np.int64)
    boundary = meta.boundary.to_numpy()
    for slots in meta.groupby(["medium", "rate", "file"]).indices.values():
        for i in slots:
            delta = np.abs(boundary[slots]-boundary[i])
            if delta.max() > 0:
                result[i] = slots[delta.argmax()]
    assert (result >= 0).all() and (boundary != boundary[result]).all()
    return result


def features(archive, past, meta, item, ledger, fold, role):
    dt = item.base.fine.data.rates
    assert torch.equal(common_observed(past, dt), item.base.fine.data.past)
    donor = assign_donors(meta)
    labels = meta.assign(fold=fold, role=role, donor_file=meta.file.iloc[donor].to_numpy(),
                         donor_boundary=meta.boundary.iloc[donor].to_numpy())
    keys = np.asarray(tensor_keys(past))
    assert (keys != keys[donor]).all()
    labels = labels.assign(target_hash=keys, donor_hash=keys[donor])
    ledger.append(labels)
    clean, hidden = archive.lookup(past)
    return choices(clean, hidden, donor)


def training_metadata(bank, fold):
    a, b, _, match, *_ = bank.fold(fold)
    n = len(a.data["rows"])
    ids = matched_ids(match, n)
    i, j = ids["measured"], [k-n for k in ids["numerical"]]
    meta = pd.concat((metadata(a, i, "measured"), metadata(b, j, "numerical")), ignore_index=True)
    return torch.cat((a.data["x"][i], b.data["x"][j])), meta


def learn(path, pack, field, truth, schedule, evals, arm, identity, seed):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = TerminalState().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, development = [], []
    start = perf_counter()
    for step, batch in enumerate(schedule, 1):
        i = torch.as_tensor(batch, device=truth.device)
        residual = model(pack, i, field)
        target = truth[i]
        risk = (residual-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        (risk/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [part.weight.grad.norm() for part in (model.mixer[-1], model.extra[0], model.query[0])]
        if step == 1:
            assert residual.count_nonzero() == 0 and grads[0] > 0
        if step == 2:
            assert min(grads) > 0
        optimizer.step()
        pieces = (risk, target.square().mean(), residual.square().mean(), (target*residual).mean(), norm, *grads)
        trace.append([step, perf_counter()-start, *torch.stack(pieces).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, item, rated, actual, _ in evals:
                prediction = infer(model, item, rated)
                loss = (prediction-actual).square().mean((1, 2, 3, 4))
                ground = actual.square().mean((1, 2, 3, 4))
                table = pd.DataFrame(dict(file=panel.data["rows"].file, loss=loss.cpu().numpy(),
                                          zero=ground.cpu().numpy()))
                value = table.groupby("file")[["loss", "zero"]].mean().mean()
                development.append([step, panel.scope, value.loss, value.zero])
    traces = pd.DataFrame(trace, columns=("step", "seconds", "state_mse", "target_energy", "predict_energy",
                                          "alignment", "gradient", "head_grad", "terminal_grad", "query_grad"))
    assert np.isfinite(traces).all().all()
    if path:
        traces.to_csv(path / "train.csv", index=False)
        pd.DataFrame(development, columns=("step", "scope", "state_mse", "zero_mse")).to_csv(
            path / "validation.csv", index=False)
        save_receipt(path, "receipt.json", definition=identity, updates=len(schedule), seed=seed, arm=arm,
                     examples=sum(map(len, schedule)), distinct_windows=len(pack),
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)
    else:
        effect = 100*(1-traces.state_mse.iloc[-1]/traces.target_energy.iloc[-1])
        print(f"{arm}: {len(schedule)} steps, real batch state-MSE reduction {effect:.3f}%", flush=True)
    return traces


def restore(path, step):
    file = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][file.name] == sha_file(file)
    model = TerminalState().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


def run(mode):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    setup = OUT / "definition.json"
    names = ("TERMINAL.md", Path(__file__).name, "terminal_state.py")
    identity = dict(code={name: sha_file(ROOT / name) for name in names}, source=bank.provenance,
                    archive=sha_file(RECORD / "receipt.json"), reference=sha_file(EXPERTS / "receipt.json"),
                    supervision=sha_file(ROOT / "fits" / "42" / "definition.json"), seed=42, steps=list(STEPS),
                    arms=list(ARMS))
    if mode != "smoke":
        OUT.mkdir(exist_ok=True)
    if mode == "fit":
        if not setup.exists():
            write(setup, identity)
        assert read_json(setup) == identity
    raw, state, ledger, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        input_, y, schedule, held = batches(bank, archive, fold, coverage, basis, experts, held=mode == "fit")
        past, meta = training_metadata(bank, fold)
        training = features(archive, past, meta, input_, ledger, fold, "source")
        truth = targets(input_, y)[0]
        if mode == "smoke":
            for name, value in zip(ARMS, training):
                learn(None, input_, value, truth, schedule[:4], [], name, None, 42)
            return
        if mode == "overfit":
            traces = []
            for name, value in zip(ARMS, training):
                t = learn(None, input_, value, truth, [schedule[0]]*160, [], name, None, 42)
                traces.append(t.assign(arm=name))
            pd.concat(traces, ignore_index=True).to_csv(OUT / "same_real_batch.csv", index=False)
            return
        checked = []
        for p, item, reference in held:
            medium = "measured" if p.scope.startswith("measured") else "numerical"
            rows = metadata(p, slice(None), medium)
            fields = features(archive, p.data["x"], rows, item, ledger, fold, p.scope)
            checked.append((p, item, fields, targets(item, p.data["y"])[0], reference))
        for j, (name, value) in enumerate(zip(ARMS, training)):
            path = OUT / str(fold) / name
            evals = [(p, item, feat[j], actual, base) for p, item, feat, actual, base in checked]
            learn(path, input_, value, truth, schedule, evals, name, sha_file(setup), 42)
            fits[f"{fold}/{name}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = restore(path, step)
                for p, item, feature, actual, base in evals:
                    estimate = infer(model, item, feature)
                    state_rows(state, p, fold, 42, step, name, estimate, actual)
                    for key in ("previous", "current"):
                        point = fixed_probe(item, estimate, base, key)
                        records(raw, p, fold, f"{name}_{key}", step, 42, point.cpu())
            print(f"{name} fold {fold} complete", flush=True)
    with_columns(pd.DataFrame(raw)).to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(state, ignore_index=True).to_csv(OUT / "state_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(ledger, ignore_index=True).to_csv(OUT / "donors.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", definition=sha_file(setup), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("fit", "smoke", "overfit"), nargs="?", default="fit")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.mode)
