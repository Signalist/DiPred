"""Screen matched genuine residuals behind the same frozen issued mixture."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_diagonal_correction import AUX as SPAN_AUX, aux as prior_aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import SPAN, measure, prepare_input, span_head
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive, RECORD
from pair_model import ARMS, PairCorrection, predict, prepare
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"


def train(path, inputs, y, schedule, validation, arm, seed, identity):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = PairCorrection().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    train_log, dev_log = [], []
    start = perf_counter()
    for step, positions in enumerate(schedule, 1):
        index = torch.as_tensor(positions, device=y.device)
        point, delta, z = model(inputs, index, arm)
        loss = monitored_loss(point, y[index])
        optimizer.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        grads = [layer.weight.grad.norm() for layer in (model.decode[-1], model.value[0], model.key, model.query[0])]
        signed_grad = model.value[0].weight.grad[:, -4:].norm()
        if step == 1:
            assert torch.equal(point, inputs.anchor[index]) and delta.count_nonzero() == 0 and grads[0] > 0
        if step == 2:
            assert min(grads) > 0 and bool(signed_grad > 0) == (arm != "direct")
        optimizer.step()
        trace = (*loss, delta.square().mean(), z.var(unbiased=False), norm, *grads, signed_grad)
        train_log.append([step, perf_counter()-start, *torch.stack(trace).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, packet, _ in validation:
                dev_log.append([step, panel.scope, *measure(panel, predict(model, packet, arm)[0])])
    cols = ("step", "seconds", "mse", "first", "early5", "late5", "energy", "state_variance",
            "gradient", "head_gradient", "state_gradient", "key_gradient", "query_gradient", "signed_gradient")
    log = pd.DataFrame(train_log, columns=cols)
    assert np.isfinite(log).all().all()
    if not path:
        print(f"{arm}: exact anchor at initialization and active support and query gradients at step 2", flush=True)
        return
    log.to_csv(path / "train.csv", index=False)
    pd.DataFrame(dev_log, columns=("step", "scope", "mse", "mse_2_20", "first", "early5", "late5")).to_csv(
        path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=identity, arm=arm, seed=seed, updates=len(schedule),
                 examples=sum(map(len, schedule)), distinct_windows=len(inputs),
                 parameters=sum(p.numel() for p in model.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def load(path, step):
    weights = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][weights.name] == sha_file(weights)
    net = PairCorrection().cuda().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net


def run(smoke, seed):
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, stats, experts, auxiliaries, span, span_auxiliary = map(
        verify, (COVERAGE, BASIS, EXPERTS, AUX, SPAN, SPAN_AUX))
    target = OUT / str(seed)
    spec = target / "definition.json"
    files = ("PROTOCOL.md", Path(__file__).name, "pair_model.py", "observed_pairs.py")
    design = dict(code={k: sha_file(ROOT / k) for k in files}, data=bank.provenance,
                  cache=sha_file(RECORD / "receipt.json"), schedule=sha_file(COVERAGE / "receipt.json"),
                  reference=sha_file(EXPERTS / "receipt.json"), auxiliaries=sha_file(AUX / "receipt.json"),
                  frozen_competitor=sha_file(SPAN / "receipt.json"), seed=seed, arms=list(ARMS), steps=list(STEPS))
    if not smoke:
        target.mkdir(parents=True, exist_ok=True)
        if not spec.exists():
            write(spec, design)
        assert read_json(spec) == design
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        source, y, order, held = batches(bank, archive, fold, coverage, stats, experts, held=not smoke)
        models = auxiliary(fold, auxiliaries)
        past, meta = training_metadata(bank, fold)
        assert np.array_equal(source.base.fine.data.rates.cpu(), meta.rate.to_numpy())
        ids = torch.arange(len(past), device=y.device)
        p = issued(source, ids)
        fit = prepare(source, p, past, models)
        print(f"fold {fold}: {len(past)} strictly matched source windows", flush=True)
        if smoke:
            for arm in ARMS:
                train(None, fit, y, order[:5], [], arm, seed, None)
            return
        prefix, strong = prior_aux(fold, span_auxiliary), span_head(fold, span)
        evaluation = []
        for panel, legal, point in held:
            record = prepare(legal, point, panel.data["x"], models)
            evaluation.append((panel, record, point))
            more = prepare_input(legal, prefix, strong).base
            records(raw, panel, fold, "issued_experts", 0, seed, point.cpu())
            records(raw, panel, fold, "span_anchor", 0, seed, more.cpu())
        for arm in ARMS:
            path = target / str(fold) / arm
            train(path, fit, y, order, evaluation, arm, seed, sha_file(spec))
            fits[f"{fold}/{arm}"] = sha_file(path / "receipt.json")
            for step in STEPS:
                model = load(path, step)
                for panel, trigger, point in evaluation:
                    result, delta = predict(model, trigger, arm)
                    records(raw, panel, fold, arm, step, seed, result.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed, panel, arm, fold, panel.data["y"]-point, delta)
            print(f"fold {fold} seed {seed} {arm} complete", flush=True)
    rows = with_columns(pd.DataFrame(raw))
    keys = ["scope", "fold", "file", "rate", "boundary", "arm", "seed", "checkpoint"]
    assert not rows.duplicated(keys+["lead"]).any() and rows.groupby(keys).lead.nunique().eq(20).all()
    rows.to_csv(target / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).assign(seed=seed, checkpoint=480).to_csv(
        target / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(target, "receipt.json", definition=sha_file(spec), fits=fits,
                 updates=len(fits)*STEPS[-1], new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke, args.seed)
