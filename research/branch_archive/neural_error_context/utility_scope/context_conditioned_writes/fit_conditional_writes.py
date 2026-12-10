"""Run matched mixed-supervision training for local state writes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from conditional_head import ARMS, ConditionalHead
from fit_blend import SEEDS, draws
from fit_dynamic import setup
from fit_mixed_piv import OUT as MIXED, STEPS, base_meta, dosage, subset, union, weights
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge
from split_field_net import StateCorrector
from split_state_data import assemble

HERE = Path(__file__).resolve().parent
OUT = HERE / "fits"


def fit(p, y, w, schedule, path, arm, seed, specification):
    if (path / "receipt.json").exists():
        receipt = trusted(path, "train.csv")
        assert receipt["definition"] == specification and receipt["updates"] == len(schedule)
        return
    path.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    net = ConditionalHead().cuda()
    count = sum(v.numel() for v in net.parameters())
    assert count == 19616
    torch.manual_seed(seed)
    template = StateCorrector().cuda().state_dict()
    assert all(torch.equal(v, template[k]) for k, v in net.state_dict().items())
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.001)
    start, log, traces = perf_counter(), [], []
    for step, members in enumerate(schedule, 1):
        idx = torch.as_tensor(members, device=y.device)
        pred, inc, state = net(p, idx, arm)
        error = (y[idx]-pred).square().mean((1, 3, 4))
        loss = (error.mean(1)/w[idx]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .8)
        decoder, init, query, transition = (layer.weight.grad.norm() for layer in
                                           (net.decoder[-1], net.observed[0], net.encoder[0], net.transition))
        if step == 1:
            assert torch.equal(pred, p.centre[idx]) and decoder.item() > 0
        if step == 2:
            assert min(init.item(), query.item(), transition.item()) > 0
        optimizer.step()
        per_lead = state.detach().var(dim=(0, 1, 3, 4), unbiased=False)
        traces.append(per_lead.cpu().tolist())
        values = (loss, error.mean(), error[:, 0].mean(), error[:, :5].mean(), error[:, -5:].mean(),
                  inc.square().mean(), per_lead.mean(), grad, decoder, init, query, transition)
        log.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
    cols = ("step", "seconds", "weighted_loss", "mse", "first", "early5", "late5", "increment_energy",
            "state_variance", "gradient", "decoder_gradient", "initial_gradient", "query_gradient", "state_gradient")
    trace = pd.DataFrame(log, columns=cols)
    lead = pd.DataFrame(traces, columns=[f"lead{i}" for i in range(1, 21)]).assign(step=np.arange(1, len(traces)+1))
    assert np.isfinite(trace.to_numpy()).all() and np.isfinite(lead.to_numpy()).all()
    trace.to_csv(path / "train.csv", index=False)
    lead.to_csv(path / "state_leads.csv.gz", index=False, compression=GZIP)
    save(path, definition=specification, arm=arm, seed=seed, updates=len(schedule), parameters=count,
         initial_matches_original=True, new_native_denoises=0, new_confirmation_opened=0)


@torch.inference_mode()
def predict(p, arm, checkpoint):
    trusted(checkpoint.parent, checkpoint.name)
    net = ConditionalHead().cuda().eval()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    ids = torch.arange(len(p.centre), device=p.centre.device)
    return tuple(torch.cat(chunks) for chunks in zip(*(net(p, j, arm) for j in ids.split(16))))


def records(folder, scope, meta, p, y, seed, arms):
    rows = []
    y, centre = y.cpu(), p.centre.cpu()
    for step in STEPS:
        output_rows(rows, meta, BASE, step, seed, centre, y, centre)
        for name in arms:
            pred, _, _ = predict(p, name, folder / name / f"step{step}.pt")
            output_rows(rows, meta, name, step, seed, pred.cpu(), y, centre)
    table = pd.DataFrame(rows)
    keys = ["domain", "panel", "file", "origin", "rate", "arm", "checkpoint"]
    assert table.groupby(keys).lead.nunique().eq(20).all()
    assert not table.duplicated([*keys, "lead"]).any()
    dest = folder / scope
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / "physical_leads.csv.gz", index=False, compression=GZIP)
    save(dest, scope=scope, windows=len(meta), new_native_denoises=0, new_confirmation_opened=0)
    print(seed, folder.name, scope, "scored", len(meta), flush=True)


def run(rows, raw, stamp, fold, seed, arms):
    parent = MIXED / str(seed) / str(fold)
    note = trusted(parent, "substitutions.csv.gz")
    reference = json.loads((parent / "definition.json").read_text())
    assert note["definition"] == digest(parent / "definition.json")
    p, y, scale, risk, eligible, views, sources = prepare(rows, raw, stamp, fold)
    m, q, z, _, receipt = loaded_bridge(fold)
    excluded = () if fold == "deployment" else SPLITS[fold]
    ids = np.flatnonzero(m.panel.eq("source_new") & ~m.group.isin(excluded))
    draws_ = np.concatenate([draws(rows, eligible, s) for s in (seed, seed+159, seed+160)])
    schedule, donor = dosage(rows, m, ids, draws_, seed)
    check = pd.read_csv(parent / "substitutions.csv.gz")
    assert np.array_equal(check[["measured_i", "measured_j"]].to_numpy(), donor)
    assert np.array_equal(check[["numeric_i", "numeric_j"]].to_numpy(), draws_[:, :2])
    measured, risk_measured = weights(m, q, z, ids)
    assert risk == reference["norms"]["numeric"] and risk_measured == reference["norms"]["measured"]
    assert reference["source"] == stamp and reference["measured"] == receipt
    folder = OUT / str(seed) / str(fold)
    folder.mkdir(exist_ok=True, parents=True)
    definition = folder / "definition.json"
    write(definition, dict(source=stamp, numeric=sources, measured=receipt, seed=seed, fold=fold,
                           arms=list(arms), code=digest(Path(__file__)), head=digest(HERE/"conditional_head.py"),
                           protocol=digest(HERE/"PROTOCOL.md"), prior=digest(parent/"receipt.json"),
                           schedule=digest(parent/"substitutions.csv.gz"), prior_risk=reference["norms"]))
    full, target, w = union(p,q), torch.cat((y,z)), torch.cat((scale,measured))
    for arm in arms:
        fit(full, target, w, schedule["full"], folder/arm, arm, seed, digest(definition))
        print(seed, fold, arm, "trained", flush=True)
    del full, target, w
    for scope, r, x, anchor, j, _ in views:
        if scope == "source_balanced":
            continue
        scope_stamp = stamp if scope.startswith("source") else data(scope)[2]
        package, _ = assemble(r, x, anchor, j, scope_stamp, fold, scope)
        records(folder, scope, r.iloc[j], package, x["y"][j], seed, arms)
    if fold != "deployment":
        panel = "measured_expanded" if fold == 3 else "measured_original"
        chosen = np.flatnonzero(m.panel.eq(panel) & m.group.isin(excluded))
        records(folder, panel, base_meta(m.iloc[chosen]), subset(q,chosen), z[chosen], seed, arms)
    save(folder, definition=digest(definition), updates=len(draws_)*len(arms),
         new_native_denoises=0, new_confirmation_opened=0, matched_training_recipe=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folds", nargs="+", type=int, choices=range(4), default=list(range(4)))
    a.add_argument("--seed", type=int, choices=SEEDS, default=42)
    a.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    a.add_argument("--deploy", action="store_true")
    opts = a.parse_args()
    setup()
    rows, raw, stamp = data("source")
    for fold in ("deployment",) if opts.deploy else opts.folds:
        run(rows, raw, stamp, fold, opts.seed, tuple(dict.fromkeys(opts.arms)))
