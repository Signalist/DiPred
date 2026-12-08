"""Screen matched neural residual exchange with real source and held trajectories."""

from fit_driven import (
    BASE, MONITOR, OUT as DRIVEN, evaluation_inputs, losses, predict, source_records, training_inputs,
)

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from episode_model import UNIT
from exchange_state import ARMS, ExchangeState, edge_update
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from physical_fields import SCOPES
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
STEPS = (120, 240)
SEED = 42


@torch.inference_mode()
def audit(model, data, arm, ids):
    h = data.query[ids, :4, 0].double()
    v = data.query[ids, 4:8, 0].double()
    delta = edge_update(h, v, True)
    torch.testing.assert_close(delta.sum((-1, -2)), torch.zeros_like(delta[..., 0, 0]),
                               atol=2e-12, rtol=0)
    for axis, field in ((-1, h), (-2, v)):
        perturb = torch.zeros_like(field)
        perturb.select(axis, perturb.size(axis) - 1).copy_(field.select(axis, 0))
        a, b = (perturb, torch.zeros_like(v)) if axis == -1 else (torch.zeros_like(h), perturb)
        assert torch.count_nonzero(edge_update(a, b, True)).item() == 0
    model.decoder[-1].weight.normal_(generator=torch.Generator(device=ids.device).manual_seed(5223))
    q, center = data.query.clone(), data.anchor.clone()
    q[ids, :, 9:] += .25
    center[ids, :, 9:] -= .25
    a = model(data, ids, arm)
    b = model(replace(data, query=q, anchor=center), ids, arm)
    for actual, changed in zip(a, b):
        torch.testing.assert_close(actual[:, :, :9], changed[:, :, :9], rtol=0, atol=0)
    assert not torch.equal(a[1][:, :, 9:], b[1][:, :, 9:])
    model.decoder[-1].weight.zero_()
    return float(delta.sum((-1, -2)).abs().max())


def train(out, data, truth, order, held, arm, check, checkpoints, definition):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = ExchangeState().cuda()
    audit_error = audit(model, data, arm, torch.as_tensor(order[0][:2], device=truth.device))
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    trace, held_risk = [], []
    start = perf_counter()
    for step, slots in enumerate(order, 1):
        ids = torch.as_tensor(slots, device=truth.device)
        forecast, delta, state, gate, moved = model(data, ids, arm)
        error = losses(forecast, truth[ids])
        opt.zero_grad(set_to_none=True)
        (error[0] / UNIT**2).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        layers = [model.decoder[-1], model.query[0], model.support_value, model.transition, model.initial]
        grads = [layer.weight.grad.norm() for layer in layers]
        if step == 1:
            assert torch.equal(forecast, data.anchor[ids]) and grads[0] > 0
        if step == 2:
            assert min(grads) > 0, (arm, grads)
        opt.step()
        net = moved.sum((-1, -2)).abs().amax()
        if arm != "same_sign_recurrent":
            assert net < 5e-5, (arm, net)
        fields = (*error, delta.square().mean(), state.var(unbiased=False), gate.mean(), gate.std(unbiased=False),
                  moved.square().mean(), net, norm, *grads)
        trace.append([step, perf_counter() - start, *torch.stack(fields).detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(model.state_dict(), out / f"step{step}.pt")
        if not check and step % 40 == 0:
            for panel, inputs in held:
                forecast, _ = predict(model, inputs, arm)
                z = (forecast - panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                risk = pd.DataFrame(np.stack((z.mean(1), z[:, 0], z[:, :5].mean(1), z[:, -5:].mean(1)), axis=1),
                                    index=panel.data["rows"].file.to_numpy(), columns=MONITOR)
                by_file = risk.groupby(level=0).mean().mean()
                held_risk.append((step, *by_file, panel.scope))
    names = ("step", "seconds", *MONITOR, "action_energy", "state_variance", "gate_mean", "gate_std",
             "exchange_energy", "max_net_exchange", "gradient", "head_grad", "query_grad",
             "support_grad", "transition_grad", "initial_grad")
    log = pd.DataFrame(trace, columns=names)
    assert np.isfinite(log.to_numpy()).all()
    log.to_csv(out / "train.csv", index=False)
    if held_risk:
        pd.DataFrame(held_risk, columns=("step", *MONITOR, "scope")).to_csv(out / "validation.csv", index=False)
    save_receipt(out, "receipt.json", definition=definition, arm=arm, seed=SEED,
                 parameters=sum(w.numel() for w in model.parameters()), examples=sum(map(len, order)),
                 distinct_windows=len(np.unique(order)), updates=len(order), spatial_sum_error=audit_error,
                 future_perturbation="exact", new_native_denoises=0)


def run(check):
    out = ROOT / ("smoke" if check else "fits")
    out.mkdir(exist_ok=True)
    old = DRIVEN / "42_240"
    standard = checked(old, "physical_leads.csv.gz")
    old_arms = ("native", "simple_refit", "pure_history", "dipred_expert", "driven_recurrent", "matched_parallel")
    saved = standard[standard.arm.isin(old_arms)]
    roster = checked(EDGE / "42", "roster.csv.gz")
    source, archive = MatchedWindows(), HiddenArchive()
    plans = [verify(x) for x in (COVERAGE, BASIS, EXPERTS, AUX)]
    baseline, ids = reference_receipts()
    combination = weights()
    checkpoints = () if check else STEPS
    code = [ROOT / name for name in ("fit_exchange.py", "exchange_state.py", "PROTOCOL.md")]
    stamp = out / "definition.json"
    write(stamp, dict(code={p.name: sha_file(p) for p in code}, data=source.provenance,
                      archive=sha_file(RECORD / "receipt.json"), reference=sha_file(old / "receipt.json"),
                      baseline=ids, arms=list(ARMS), checkpoints=list(checkpoints), seed=SEED, smoke=check))
    registration, reference_draws, output_scores, source_stats = {}, [], [], []
    for fold in range(1 if check else len(FOLDS)):
        bank = Fold(fold, source.fold(fold))
        item, y, order, panels = batches(bank, archive, fold, *plans[:3])
        direct = FrozenReference(fold, baseline)
        short = auxiliary(fold, plans[3])["forward"]
        features, meta = training_inputs(bank, fold, archive, item, y, direct.replay(item)[1],
                                         combination, short)
        assert meta.input_sha256.tolist() == roster.query('split=="source" and fold==@fold').input_sha256.tolist()
        order = order[:8 if check else STEPS[-1]]
        reference_draws.append(pd.DataFrame(order).stack().reset_index(name="slot").assign(fold=fold))
        held = []
        if not check:
            for panel, packet, expert in panels:
                if panel.scope in SCOPES:
                    p = expert if panel.scope == SCOPES[0] else direct.replay(packet)[1]
                    inputs, _, rows = evaluation_inputs(panel, packet, fold, p, combination, archive, short)
                    assert set(meta.input_sha256).isdisjoint(rows.input_sha256)
                    records(output_scores, panel, fold, BASE, 0, SEED, inputs.anchor.cpu())
                    held.append((panel, inputs))
        for arm in ARMS:
            folder = out / str(fold) / arm
            train(folder, features, y, order, held, arm, check, checkpoints, sha_file(stamp))
            registration[f"{fold}/{arm}"] = sha_file(folder / "receipt.json")
            for step in checkpoints:
                ptr = folder / f"step{step}.pt"
                assert sha_file(ptr) == verify(folder)["products"][ptr.name]
                model = ExchangeState().cuda().eval()
                model.load_state_dict(torch.load(ptr, weights_only=True, map_location="cpu"))
                p, _ = predict(model, features, arm)
                source_stats.append(source_records(meta, p, y, features.anchor, arm, step))
                for panel, inputs in held:
                    p, _ = predict(model, inputs, arm)
                    records(output_scores, panel, fold, arm, step, SEED, p.cpu())
            print(f"Fold {fold}, {arm}: {len(order)} shared updates.", flush=True)
    pd.concat(reference_draws, ignore_index=True).to_csv(out / "draws.csv.gz", index=False, compression=GZIP)
    if output_scores:
        points = with_columns(pd.DataFrame(output_scores))
        anchor_parity(points, standard, BASE, BASE)
        joined = pd.concat((points, saved), ignore_index=True)
        primary = "exchange_recurrent"
        choices = [(a, b) for a in ARMS for b in (BASE, *old_arms)]
        choices.extend((primary, b) for b in ARMS if b != primary)
        scores = fit_scores(joined, choices, STEPS)
        points.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
        pd.concat(source_stats, ignore_index=True).to_csv(out / "source_mse.csv.gz", index=False, compression=GZIP)
        scores.to_csv(out / "paired.csv", index=False)
        cols = ["scope", "checkpoint", "reference", "effect_pct", "group_lo", "group_hi"]
        print(scores.query('view=="full" and arm==@primary and metric=="mse" and rate==0')[cols]
              .round(4).to_string(index=False), flush=True)
    save_receipt(out, "receipt.json", code=sha_file(stamp), fits=registration,
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    options = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options.smoke)
