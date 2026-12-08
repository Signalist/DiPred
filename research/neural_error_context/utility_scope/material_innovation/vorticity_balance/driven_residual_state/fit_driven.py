"""Train complete legal 20-step paths with capacity-matched controls."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from audit_remaining_directions import remove
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import ARMS, DrivenState, predict
from edge_state import expand, flatten_tiles, restore_tiles
from episode_model import UNIT, coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import BASE, BASELINES, MONITOR, OUT as PREVIOUS, evaluation_inputs, losses, source_records, training_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import KEYS, SCOPES
from ridge_data import FOLDS
from run_innovations import read_json
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fits"
STEPS = (120, 240)


@torch.inference_mode()
def audit_prefix(data, ids, arm):
    rng = torch.Generator(device=ids.device).manual_seed(7373729)
    model = DrivenState().cuda().eval()
    # Make the output path nonzero, so the invariance covers the state and decoder.
    model.decoder[-1].weight.normal_(generator=rng)
    q = data.query.clone()
    point = data.anchor.clone()
    end = 9
    q[ids, :, end:] += .25
    point[ids, :, end:] -= .25
    alternate = replace(data, query=q, anchor=point)
    a, b = model(data, ids, arm), model(alternate, ids, arm)
    for left, right in zip(a, b):
        torch.testing.assert_close(left[:, :, :end], right[:, :, :end], rtol=0, atol=0)
    assert not torch.equal(a[0][:, :, end:], b[0][:, :, end:])


def train(path, source, truth, order, held, arm, seed, stamp):
    if (path / "receipt.json").exists():
        assert verify(path)["definition"] == stamp
        return
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DrivenState().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, valid = [], []
    start = perf_counter()
    for step, slots in enumerate(order, 1):
        ids = torch.as_tensor(slots, device=truth.device)
        forecast, delta, state, gate = model(source, ids, arm)
        loss = losses(forecast, truth[ids])
        opt.zero_grad(set_to_none=True)
        (loss[0] / UNIT**2).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        network = (model.decoder[-1], model.query[0], model.support_value, model.transition, model.initial)
        grads = tuple(layer.weight.grad.norm() for layer in network)
        if step == 1:
            assert torch.equal(forecast, source.anchor[ids]) and bool(grads[0] > 0)
        if step == 2:
            assert min(grads) > 0, (arm, grads)
        opt.step()
        measures = (*loss, delta.square().mean(), state.var(unbiased=False), gate.mean(),
                    gate.std(unbiased=False), norm, *grads)
        trace.append([step, perf_counter() - start, *torch.stack(measures).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if step % 40 == 0:
            for panel, data, _ in held:
                p = predict(model, data, arm)[0]
                values = (p - panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                lead = pd.DataFrame(values).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step, panel.scope, lead.mean(), lead.iloc[0], lead.iloc[:5].mean(), lead.iloc[-5:].mean()])
    data = pd.DataFrame(trace, columns=("step", "seconds", *MONITOR, "action_energy", "state_variance",
                                      "gate_mean", "gate_std", "gradient", "head_grad", "query_grad",
                                      "support_grad", "update_grad", "initial_grad"))
    assert np.isfinite(data.to_numpy()).all()
    data.to_csv(path / "train.csv", index=False)
    pd.DataFrame(valid, columns=("step", "scope", *MONITOR)).to_csv(path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", seed=seed, arm=arm, definition=stamp, updates=len(order),
                 examples=sum(map(len, order)), distinct_windows=len(np.unique(order)),
                 parameters=sum(w.numel() for w in model.parameters()), new_native_denoises=0)


def restore(path, step):
    ptr = path / f"step{step}.pt"
    assert sha_file(ptr) == verify(path)["products"][ptr.name]
    model = DrivenState().cuda().eval()
    model.load_state_dict(torch.load(ptr, map_location="cpu", weights_only=True))
    return model


@torch.inference_mode()
def measure_action(parts, panel, data, arm, fold, action):
    sample = data.anchor
    true_error = panel.data["y"] - sample
    reduced = coarse(action)
    chart = [item.reshape(-1, 40) for item in data.chart]
    vector = flatten_tiles(reduced)
    extra = expand(restore_tiles(remove(vector, chart), reduced))
    original = action - extra
    center = action.mean(2, keepdim=True).expand_as(action)
    norm = (original*extra).sum((1, 2, 3, 4))
    assert norm.abs().max() < 2e-5
    meta = panel.data["rows"][KEYS[:-1]].reset_index(drop=True).assign(scope=panel.scope, fold=fold, arm=arm)
    dims = (1, 2, 3, 4)
    info = {}
    for k, d in (("all", action), ("span", original), ("outside", extra), ("mean", center), ("dynamic", action-center)):
        info[f"{k}_alignment"] = (2 * true_error*d).mean(dims).cpu().numpy()
        info[f"{k}_energy"] = d.square().mean(dims).cpu().numpy()
    parts.append(meta.assign(reference_mse=true_error.square().mean(dims).cpu().numpy(), **info))


def run(seed, budget):
    global STEPS
    if budget == 480:
        STEPS = (120, 240, 480)
    base = PREVIOUS / "42"
    target = OUT / f"{seed}_{budget}"
    target.mkdir(parents=True, exist_ok=True)
    config = (COVERAGE, BASIS, EXPERTS, AUX)
    coverage, basis, experts, aux_book = map(verify, config)
    fixed, frozen_ids = reference_receipts()
    roster = checked(base, "roster.csv.gz")
    old_scores = checked(base, "physical_leads.csv.gz")
    dataset, archive = MatchedWindows(), HiddenArchive()
    mixture = weights()
    files = ("PROTOCOL.md", "fit_driven.py", "driven_state.py")
    design = dict(code={f: sha_file(ROOT / f) for f in files}, anchors=frozen_ids,
                  source=dataset.provenance, archive=sha_file(RECORD / "receipt.json"),
                  references=sha_file(base / "receipt.json"), steps=list(STEPS), seed=seed,
                  arms=list(ARMS), evidence=sha_file(AUX / "receipt.json"))
    stamp = target / "definition.json"
    if not stamp.exists():
        write(stamp, design)
    assert read_json(stamp) == design
    stats, actions, allocation, by_source, order_list, fits = [], [], [], [], [], {}
    for fold in range(len(FOLDS)):
        since = perf_counter()
        bank = Fold(fold, dataset.fold(fold))
        item, truth, order, held = batches(bank, archive, fold, coverage, basis, experts)
        reader = FrozenReference(fold, fixed)
        aux = auxiliary(fold, aux_book)["forward"]
        _, orthogonal = reader.replay(item)
        source, meta = training_inputs(bank, fold, archive, item, truth, orthogonal, mixture, aux)
        before = roster[roster.fold.eq(fold) & roster.split.eq("source")]
        assert meta.input_sha256.tolist() == before.input_sha256.tolist()
        ordered = order[:STEPS[-1]]
        assert len(ordered) == STEPS[-1]
        by_source.append(source_records(meta, source.anchor, truth, source.anchor, BASE, 0))
        order_list.append(pd.DataFrame(ordered).stack().reset_index(name="slot").assign(fold=fold))
        inputs = []
        for panel, features, expert in held:
            if panel.scope not in SCOPES:
                continue
            primary = expert if panel.scope == SCOPES[0] else reader.replay(features)[1]
            legal, refs, rows = evaluation_inputs(panel, features, fold, primary, mixture, archive, aux)
            assert set(rows.input_sha256).isdisjoint(meta.input_sha256)
            candidates = {k: panel.references[k] for k in BASELINES if k in panel.references}
            for label, point in {**refs, **candidates, BASE: legal.anchor}.items():
                records(stats, panel, fold, label, 0, seed, point.cpu())
            inputs.append((panel, legal, rows))
        for arm in ARMS:
            dest = target / str(fold) / arm
            audit_prefix(inputs[0][1], torch.arange(2, device=truth.device), arm)
            train(dest, source, truth, ordered, inputs, arm, seed, sha_file(stamp))
            fits[f"{fold}/{arm}"] = sha_file(dest / "receipt.json")
            for step in STEPS:
                model = restore(dest, step)
                p, _ = predict(model, source, arm)
                by_source.append(source_records(meta, p, truth, source.anchor, arm, step))
                for panel, legal, _ in inputs:
                    estimate, delta = predict(model, legal, arm)
                    records(stats, panel, fold, arm, step, seed, estimate.cpu())
                    if step == STEPS[-1]:
                        diagnostics(actions, panel, arm, fold, panel.data["y"]-legal.anchor, delta)
                        measure_action(allocation, panel, legal, arm, fold, delta)
            print(f"Fold {fold}, {arm}: {len(source)} paired-source windows, {perf_counter()-since:.1f}s",
                  flush=True)
        del source, item, held, inputs, orthogonal
    raw = with_columns(pd.DataFrame(stats))
    for arm in (BASE, "dipred_expert", "pure_history", "native"):
        anchor_parity(raw, old_scores, arm, arm)
    raw.to_csv(target / "physical_leads.csv.gz", index=False, compression=GZIP)
    result = ((actions, "action_leads"), (allocation, "action_decomposition"),
              (by_source, "source_scores"), (order_list, "draws"))
    for rows, name in result:
        pd.concat(rows, ignore_index=True).to_csv(target / f"{name}.csv.gz", index=False, compression=GZIP)
    save_receipt(target, "receipt.json", seed=seed, definition=sha_file(stamp), fits=fits,
                 updates=len(fits)*STEPS[-1], prefix_perturbation="exact", new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    cli.add_argument("--budget", type=int, choices=(240, 480), default=240)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.budget)
