"""Fit and verify genuine 20-frame corrections conditioned on observed diagonals."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from diagonal_model import ARMS, DiagonalCorrection, predict, prepare
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_dictionary import BASIS, COVERAGE, EXPERTS, OUTPUT, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_observed_diagonal import ROOT
from hidden_cache import HiddenArchive, RECORD
from prepare_prefix_direction import read_prefix
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

SHELF = ROOT / "corrector"
AUX = ROOT / "auxiliary"


def train(path, packet, y, order, validation, arm, seed, identity):
    if path and (path / "receipt.json").is_file():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DiagonalCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, dev = [], []
    started = perf_counter()
    for step, positions in enumerate(order, 1):
        i = torch.as_tensor(positions, device=y.device)
        point, delta, state = model(packet, i, arm)
        loss = monitored_loss(point, y[i])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [m.weight.grad.norm() for m in (model.decode[-1], model.value[0], model.key, model.query[0])]
        common_grad = model.value[0].weight.grad[:, -2:].norm()
        if step == 1:
            assert torch.equal(point, issued(packet.original, i)) and grads[0] > 0
        if step == 2:
            assert min(grads) > 0 and bool(common_grad > 0) == (arm != "diagonal_disagreement")
        opt.step()
        values = (*loss, delta.square().mean(), state.var(unbiased=False), norm, *grads, common_grad)
        trace.append([step, perf_counter()-started, *torch.stack(values).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, inputs, _ in validation:
                field, _ = predict(model, inputs, arm)
                error = (field-panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                m = pd.DataFrame(error).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                dev.append([step, panel.scope, m.mean(), m.iloc[1:].mean(), m.iloc[0], m.iloc[:5].mean(),
                            m.iloc[-5:].mean()])
    table = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                          "correction_energy", "state_variance", "gradient", "readout_grad",
                                          "value_grad", "key_grad", "query_grad", "common_channel_grad"))
    assert np.isfinite(table).all().all()
    if path:
        table.to_csv(path / "train.csv", index=False)
        pd.DataFrame(dev, columns=("step", "scope", "mse", "mse_2_20", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False)
        save_receipt(path, "receipt.json", definition=identity, updates=len(order), seed=seed, arm=arm,
                     examples=sum(map(len, order)), distinct_windows=len(packet),
                     parameters=sum(p.numel() for p in model.parameters()),
                     new_native_denoises=0, new_confirmation_opened=0)
    else:
        print(f"{arm}: exact issued initialization; live value, key and query gradients at step 2", flush=True)


def load(path, step):
    state = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][state.name] == sha_file(state)
    net = DiagonalCorrection().cuda().eval()
    net.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    return net


def aux(fold, receipt):
    path = AUX / str(fold)
    assert receipt["fits"][str(fold)] == sha_file(path / "receipt.json")
    return read_prefix(path)


def run(seed, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    out = SHELF / str(seed)
    names = ("FORECAST.md", "diagonal_model.py", Path(__file__).name)
    identity = dict(code={name: sha_file(ROOT / name) for name in names}, source=bank.provenance,
                    cache=sha_file(RECORD / "receipt.json"), reference=sha_file(EXPERTS / "receipt.json"),
                    aux=sha_file(AUX / "receipt.json"), slots=sha_file(OUTPUT / "42" / "definition.json"),
                    seed=seed, steps=list(STEPS), arms=list(ARMS))
    definition = out / "definition.json"
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if not definition.exists():
            write(definition, identity)
        assert read_json(definition) == identity
    raw, directions, fits = [], [], {}
    for fold in range(len(FOLDS)):
        item, y, program, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        auxiliary_model = aux(fold, auxiliary)
        source = prepare(item, auxiliary_model)
        if smoke:
            for arm in ARMS:
                train(None, source, y, program[:5], [], arm, seed, None)
            return
        targets = [(panel, prepare(legal, auxiliary_model), p) for panel, legal, p in held]
        for arm in ARMS:
            path = out / str(fold) / arm
            train(path, source, y, program, targets, arm, seed, sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = load(path, step)
                for panel, inputs, p in targets:
                    point, delta = predict(model, inputs, arm)
                    records(raw, panel, fold, arm, step, seed, point.cpu())
                    if step == STEPS[-1]:
                        diagnostics(directions, panel, arm, fold, panel.data["y"]-p, delta)
            print(f"fold {fold} {arm} seed {seed} complete", flush=True)
    frame = with_columns(pd.DataFrame(raw))
    key = ["scope", "fold", "file", "rate", "boundary", "arm", "seed", "checkpoint"]
    assert frame.groupby(key).lead.nunique().eq(20).all()
    frame.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(directions, ignore_index=True).assign(seed=seed, checkpoint=480).to_csv(
        out / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke)
