"""Retrain legal stress features and controls on matched real trajectories."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from driven_state import predict
from episode_model import UNIT, coarse
from fit_age_probe import source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import MONITOR, OUT as EDGE, losses, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from flux_context import ARMS, FluxHead, prepare
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from medium_matching import matched_ids
from physical_fields import SCOPES
from physical_scores import fit_scores
from regime_data import HISTORY
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
STEPS = (120, 240)
SEED = 42


def legal_source(bank, edges, meta, roster, short, audit):
    observed = source_observation(bank, roster, meta)
    a, b, _, match, *_ = bank.data
    size = len(a.data["rows"])
    indices = matched_ids(match, size)
    sample = [(a, indices["measured"]), (b, [j-size for j in indices["numerical"]])]
    native, history = [torch.cat([p.data["refs"][key][idx] for p, idx in sample]) for key in ("native", HISTORY)]
    relation = (coarse(native-edges.anchor) / UNIT).asinh()
    torch.testing.assert_close(relation, edges.query[:, 8:10], rtol=0, atol=0)
    return prepare(edges, observed, native, history, observed.new_tensor(meta.rate.to_numpy()), short, audit=audit)


def summarize_point(point, truth):
    squared = (point - truth).square().mean((1, 3, 4))
    return torch.stack((squared.mean(1), squared[:, 0], squared[:, :5].mean(1), squared[:, -5:].mean(1)), 1)


def fit(folder, data, truth, order, held, arm, checkpoints, definition):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = FluxHead().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    monitor, external = [], []
    started = perf_counter()
    for step, selected in enumerate(order, 1):
        ids = torch.as_tensor(selected, device=truth.device)
        result, adjustment, state, attention = model(data, ids, arm)
        error = losses(result, truth[ids])
        opt.zero_grad(set_to_none=True)
        (error[0] / UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        named_layers = (model.decoder[-1], model.query[0], model.key, model.value[0])
        grads = [module.weight.grad.norm() for module in named_layers]
        if step == 1:
            assert torch.equal(data.anchor[ids], result) and grads[0] > 0
        if step == 2:
            assert min(grads) > 0
        opt.step()
        ent = -(attention.clamp_min(1e-12).log() * attention).sum(2).mean()
        batch_stats = (*error, adjustment.square().mean(), state.var(unbiased=False), ent, gradient, *grads)
        monitor.append([step, perf_counter()-started, *torch.stack(batch_stats).detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(model.state_dict(), folder / f"step{step}.pt")
        if step % 40 == 0 and held:
            for panel, inputs in held:
                prediction, _ = predict(model, inputs, arm)
                result = summarize_point(prediction, panel.data["y"]).cpu().numpy()
                by_file = pd.DataFrame(result, index=panel.data["rows"].file, columns=MONITOR)
                external.append((step, panel.scope, *by_file.groupby(level=0).mean().mean()))
    data_columns = ("step", "seconds", *MONITOR, "delta_power", "state_variance", "attention_entropy", "gradient",
                    "output_grad", "query_grad", "key_grad", "value_grad")
    trace = pd.DataFrame(monitor, columns=data_columns)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(folder / "train.csv", index=False)
    if external:
        pd.DataFrame(external, columns=("step", "scope", *MONITOR)).to_csv(folder / "validation.csv", index=False)
    save_receipt(folder, "receipt.json", definition=definition, seed=SEED, arm=arm,
                 parameters=sum(p.numel() for p in model.parameters()), updates=len(order),
                 distinct_windows=len(np.unique(order)), samples=sum(map(len, order)), new_native_denoises=0)


def run(smoke):
    out = ROOT / ("smoke" if smoke else "fits")
    out.mkdir(exist_ok=True)
    archive, source = HiddenArchive(), MatchedWindows()
    old, roster_path = DRIVEN / "42_240", EDGE / "42"
    references = checked(old, "physical_leads.csv.gz")
    roster = checked(roster_path, "roster.csv.gz")
    specs = [verify(p) for p in (COVERAGE, BASIS, EXPERTS, AUX)]
    baseline, ids = reference_receipts()
    blend = weights()
    stamp = out / "definition.json"
    write(stamp, dict(code={p: sha_file(ROOT / p) for p in ("PROTOCOL.md", "fit_flux.py", "flux_context.py")},
                      issue_cache=sha_file(RECORD / "receipt.json"), baseline=ids, data=source.provenance,
                      roster=sha_file(roster_path / "receipt.json"), matched_reference=sha_file(old / "receipt.json"),
                      auxiliary=sha_file(AUX / "receipt.json"), arms=list(ARMS), seed=SEED, smoke=smoke))
    checkpoints = () if smoke else STEPS
    raw, schedules, source_risk, receipts = [], [], [], {}
    for fold in range(1 if smoke else len(FOLDS)):
        bank = Fold(fold, source.fold(fold))
        item, target, order, panels = batches(bank, archive, fold, *specs[:3])
        ref = FrozenReference(fold, baseline)
        short = auxiliary(fold, specs[3])["forward"]
        edges, meta = training_inputs(bank, fold, archive, item, target, ref.replay(item)[1], blend, short)
        data = legal_source(bank, edges, meta, roster.query('fold==@fold and split=="source"'), short, True)
        schedule = order[:8 if smoke else STEPS[-1]]
        schedules.append(pd.DataFrame(schedule).stack().reset_index(name="slot").assign(fold=fold))
        held = []
        if not smoke:
            for panel, packet, oracle in panels:
                if panel.scope not in SCOPES:
                    continue
                expert = oracle if panel.scope == SCOPES[0] else ref.replay(packet)[1]
                edges, _, rows = evaluation_inputs(panel, packet, fold, expert, blend, archive, short)
                assert set(rows.input_sha256).isdisjoint(meta.input_sha256)
                x = panel.data["x"]
                p = panel.data["refs"]
                rates = x.new_tensor(rows.rate.to_numpy())
                ready = prepare(edges, x, p["native"], p[HISTORY], rates, short, audit=True)
                held.append((panel, ready))
                records(raw, panel, fold, BASE, 0, SEED, ready.anchor.cpu())
        for arm in ARMS:
            folder = out / str(fold) / arm
            fit(folder, data, target, schedule, held, arm, checkpoints, sha_file(stamp))
            receipts[f"{fold}/{arm}"] = sha_file(folder / "receipt.json")
            for step in checkpoints:
                path = folder / f"step{step}.pt"
                assert sha_file(path) == verify(folder)["products"][path.name]
                model = FluxHead().cuda().eval()
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                predicted, _ = predict(model, data, arm)
                source_risk.append(source_records(meta, predicted, target, data.anchor, arm, step))
                for panel, ready in held:
                    predicted, _ = predict(model, ready, arm)
                    records(raw, panel, fold, arm, step, SEED, predicted.cpu())
            print(f"Fold {fold}, {arm}: {len(schedule)} matched velocity-MSE updates.", flush=True)
    pd.concat(schedules, ignore_index=True).to_csv(out / "draws.csv.gz", index=False, compression=GZIP)
    if raw:
        points = with_columns(pd.DataFrame(raw))
        anchor_parity(points, references, BASE, BASE)
        competing = ("native", "simple_refit", "pure_history", "dipred_expert", "matched_parallel")
        merged = pd.concat((points, references[references.arm.isin(competing)]), ignore_index=True)
        comparisons = [(arm, ref) for arm in ARMS for ref in (BASE, *competing)]
        comparisons.extend((ARMS[0], ref) for ref in ARMS[1:])
        scores = fit_scores(merged, comparisons, STEPS)
        scores.to_csv(out / "paired.csv", index=False)
        points.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
        pd.concat(source_risk, ignore_index=True).to_csv(out / "source_mse.csv.gz", index=False, compression=GZIP)
        cols = ["scope", "checkpoint", "reference", "effect_pct", "group_lo", "group_hi"]
        primary = ARMS[0]
        print(scores.query('view=="full" and arm==@primary and metric=="mse" and rate==0')[cols]
              .round(5).to_string(index=False), flush=True)
    save_receipt(out, "receipt.json", definition=sha_file(stamp), fits=receipts,
                 tensor_decomposition_verified=True, norm_controls_verified=True, observation_prefix_verified=True,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    options = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options.smoke)
