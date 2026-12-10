"""Test source risk scale and numerical supervision on a fixed forecast architecture."""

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
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_relative_risk import fit_weights
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

OUT = ROOT / "source_risk"
POLICIES = ("fractional", "measured")
MODES = (ARMS[0], ARMS[3])


def gradient_comparison(slices, model):
    layers = (model.query[0].weight, model.value[0].weight, model.decode[-1].weight)
    flat = [torch.cat([g.flatten() for g in torch.autograd.grad(v, layers, retain_graph=True)])
            for v in slices]
    a, b = flat
    sizes = a.norm(), b.norm()
    return [float(z) for z in (*sizes, (a*b).sum()/(sizes[0]*sizes[1]).clamp_min(1e-16))]


def train(path, items, y, program, held, arm, weights, measured, identity):
    if (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    net = DiagonalCorrection().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    history, raw_grads, valid = [], [], []
    start = perf_counter()
    active = 0
    for step, slots in enumerate(program, 1):
        i = torch.as_tensor(slots, device=y.device)
        point, delta, state = net(items, i, arm)
        loss = monitored_loss(point, y[i])
        mse = (point-y[i]).square().mean((1, 2, 3, 4))
        w = weights[i]
        objective = torch.dot(w, mse)/w.sum()
        a = measured[i]
        active += int(w.count_nonzero())
        real, number = mse[a].mean(), mse[~a].mean()
        if step in (1, 2, 48, 120, 240, 360, 480):
            raw_grads.append([step, *gradient_comparison((real/UNIT**2, number/UNIT**2), net)])
        opt.zero_grad(set_to_none=True)
        (objective/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        grads = [m.weight.grad.norm() for m in (net.decode[-1], net.value[0], net.key, net.query[0])]
        if step == 1:
            assert torch.equal(point, issued(items.original, i)) and grads[0] > 0
        if step == 2:
            assert min(grads) > 0
        opt.step()
        row = (*loss, objective, real, number, delta.square().mean(), state.var(unbiased=False), norm, *grads)
        history.append([step, perf_counter()-start, *torch.stack(row).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
        if step % 48 == 0:
            for panel, pack, _ in held:
                forecast = predict(net, pack, arm)[0]
                risk = (forecast-panel.data["y"]).square().mean((1, 3, 4)).cpu()
                mean = pd.DataFrame(risk.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step, panel.scope, mean.mean(), mean.iloc[1:].mean(), mean.iloc[0],
                              mean.iloc[:5].mean(), mean.iloc[-5:].mean()])
    trace = pd.DataFrame(history, columns=("step", "seconds", "mse", "first", "early5", "late5", "objective",
                                           "measured_mse", "numerical_mse", "energy", "state_variance", "gradient",
                                           "readout_grad", "value_grad", "key_grad", "query_grad"))
    assert np.isfinite(trace).all().all()
    trace.to_csv(path / "train.csv", index=False)
    pd.DataFrame(raw_grads, columns=("step", "measured_norm", "numerical_norm", "gradient_cosine")).to_csv(
        path / "source_gradients.csv", index=False)
    pd.DataFrame(valid, columns=("step", "scope", "mse", "mse_2_20", "first", "early5", "late5")).to_csv(
        path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=identity, updates=len(program), arm=arm, seed=42,
                 parameters=sum(p.numel() for p in net.parameters()), examples=sum(map(len, program)),
                 nonzero_supervision=active, new_native_denoises=0, new_confirmation_opened=0)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    OUT.mkdir(exist_ok=True)
    definition = OUT / "definition.json"
    config = dict(original=sha_file(SHELF / "42" / "receipt.json"), aux=sha_file(AUX / "receipt.json"),
                  code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "SOURCE_RISK.md"),
                  policies=list(POLICIES), arms=list(MODES), steps=list(STEPS), seed=42, source=bank.provenance)
    if not definition.exists():
        write(definition, config)
    assert read_json(definition) == config
    raw, signed, scales, fits = [], [], [], {}
    for fold in range(len(FOLDS)):
        item, y, order, survey = batches(bank, archive, fold, coverage, basis, experts)
        past, meta = training_metadata(bank, fold)
        assert len(meta) == len(item) == len(past)
        prefix = aux(fold, auxiliary)
        state = prepare(item, prefix)
        held = [(p, prepare(value, prefix), point) for p, value, point in survey]
        index = torch.arange(len(item), device=y.device)
        fractional, domains = fit_weights(issued(item, index), y, meta)
        flags = torch.as_tensor(meta.medium.eq("measured").to_numpy(), device=y.device)
        assert all(flags[i].sum() == len(i)//2 for i in order)
        scales.append(domains.reset_index().assign(fold=fold))
        sources = (fractional, flags.float())
        for label, weights in zip(POLICIES, sources):
            for arm in MODES:
                name = f"{label}_{arm}"
                path = OUT / str(fold) / name
                train(path, state, y, order, held, arm, weights, flags, sha_file(definition))
                fits[f"{fold}/{name}"] = sha_file(path / "receipt.json")
                for step in STEPS:
                    model = load(path, step)
                    for panel, packet, p in held:
                        v, delta = predict(model, packet, arm)
                        records(raw, panel, fold, name, step, 42, v.cpu())
                        if step == STEPS[-1]:
                            diagnostics(signed, panel, name, fold, panel.data["y"]-p, delta)
                print(f"fold {fold} {name} complete", flush=True)
    with_columns(pd.DataFrame(raw)).to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(scales, ignore_index=True).to_csv(OUT / "source_scales.csv", index=False)
    save_receipt(OUT, "receipt.json", definition=sha_file(definition), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
