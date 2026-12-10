"""Run a fixed-anchor screen for legal dynamic corrections on blocked real windows."""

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
from diagonal_model import prepare
from dynamic_model import MODES, DynamicCorrection, packet, predict
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_diagonal_correction import AUX, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_subspaces import OUT as SPAN, load as load_span, predict as predict_span
from hidden_cache import HiddenArchive, RECORD
from intersection import audit, defect
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"


def span_head(fold, receipt):
    path = SPAN / str(fold) / "span_trained"
    assert receipt["fits"][f"{fold}/span_trained"] == sha_file(path / "receipt.json")
    return load_span(path, 480)


def prepare_input(item, prefix, span):
    diagonal = prepare(item, prefix)
    base = predict_span(span, diagonal, "span_trained")[0].clone()
    return packet(diagonal, base)


def measure(panel, point):
    error = (point-panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
    mean = pd.DataFrame(error).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
    return [mean.mean(), mean.iloc[1:].mean(), mean.iloc[0], mean.iloc[:5].mean(),
            mean.iloc[-5:].mean()]


def train(path, inputs, y, order, held, mode, seed, identity):
    if path and (path / "receipt.json").is_file():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DynamicCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, validation = [], []
    start = perf_counter()
    for step, positions in enumerate(order, 1):
        ids = torch.as_tensor(positions, device=y.device)
        point, delta, state = model(inputs, ids, mode)
        losses = monitored_loss(point, y[ids])
        opt.zero_grad(set_to_none=True)
        (losses[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        layers = (model.decode[-1], model.generate, model.initialize, model.key, model.query[0])
        grads = [layer.weight.grad.norm() for layer in layers]
        common = model.value[0].weight.grad[:, -2:].norm()
        if step == 1:
            assert torch.equal(point, inputs.base[ids]) and torch.count_nonzero(delta) == 0
            assert grads[0] > 0
        if step == 2:
            assert min(grads) > 0 and bool(common > 0) == (mode != "exact_disagreement")
        opt.step()
        values = (*losses, delta.square().mean(), state.var(unbiased=False), norm, *grads, common)
        trace.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, item, _ in held:
                value, update = predict(model, item, mode)
                remainder = defect(update, item.projector.bases)
                assert remainder[1] < 2e-7
                if mode != "orthogonal_recurrent":
                    assert remainder[0] < 2e-7
                validation.append([step, panel.scope, *measure(panel, value), *remainder])
    table = pd.DataFrame(trace, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                        "update_energy", "state_variance", "gradient", "readout_grad",
                                        "innovation_grad", "initial_grad", "key_grad", "query_grad",
                                        "common_channel_grad"))
    assert np.isfinite(table.to_numpy()).all()
    if not path:
        print(f"{mode}: exact anchor and zero output at initialization; live state and encoder at step 2",
              flush=True)
        return
    table.to_csv(path / "train.csv", index=False)
    columns = ("step", "scope", "mse", "mse_2_20", "first", "early5", "late5",
               "mean_defect", "orthogonal_defect")
    pd.DataFrame(validation, columns=columns).to_csv(path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=identity, updates=len(order), mode=mode, seed=seed,
                 examples=sum(map(len, order)), distinct_windows=len(inputs),
                 parameters=sum(p.numel() for p in model.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def load(path, step):
    weights = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][weights.name] == sha_file(weights)
    net = DynamicCorrection().cuda().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net


def run(smoke, seed):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, auxiliary, span = map(verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN))
    target = OUT / str(seed)
    setup = target / "definition.json"
    names = ("PROTOCOL.md", "fit_dynamics.py", "dynamic_model.py", "intersection.py")
    definition = dict(code={name: sha_file(ROOT / name) for name in names},
                      source=bank.provenance, cache=sha_file(RECORD / "receipt.json"),
                      frozen={path.name: sha_file(path / "receipt.json") for path in
                              (COVERAGE, EXPERTS, AUX, SPAN)},
                      folds=len(FOLDS), seed=seed, steps=list(STEPS), modes=list(MODES))
    if not smoke:
        target.mkdir(parents=True, exist_ok=True)
        if not setup.exists():
            write(setup, definition)
        assert read_json(setup) == definition
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        started = perf_counter()
        item, y, order, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        prefix = aux(fold, auxiliary)
        anchor = span_head(fold, span)
        source = prepare_input(item, prefix, anchor)
        errors = y[:4]-source.base[:4]
        print(f"fold {fold}, projection residual defects {audit(source.projector, errors)}, "
              f"{len(y)} source windows, loaded in {perf_counter()-started:.1f}s", flush=True)
        if smoke:
            for mode in MODES:
                train(None, source, y, order[:5], [], mode, seed, None)
            return
        evaluation = [(panel, prepare_input(legal, prefix, anchor), p) for panel, legal, p in held]
        for panel, inputs, p in evaluation:
            records(raw, panel, fold, "span_anchor", 0, seed, inputs.base.cpu())
            records(raw, panel, fold, "issued_experts", 0, seed, p.cpu())
        for mode in MODES:
            path = target / str(fold) / mode
            train(path, source, y, order, evaluation, mode, seed, sha_file(setup))
            fits[f"{fold}/{mode}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                net = load(path, step)
                for panel, inputs, _ in evaluation:
                    point, delta = predict(net, inputs, mode)
                    records(raw, panel, fold, mode, step, seed, point.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed, panel, mode, fold, panel.data["y"]-inputs.base, delta)
            now = perf_counter()
            print(f"fold {fold} seed {seed} {mode} done at {now-started:.1f}s", flush=True)
        del item, source, held, evaluation
    frame = with_columns(pd.DataFrame(raw))
    keys = ["scope", "fold", "file", "rate", "boundary", "arm", "seed", "checkpoint"]
    assert frame.groupby(keys).lead.nunique().eq(20).all()
    frame.to_csv(target / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).assign(seed=seed, checkpoint=480).to_csv(
        target / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(target, "receipt.json", definition=sha_file(setup), fits=fits,
                 updates=len(fits)*STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke, args.seed)
