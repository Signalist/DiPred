"""Fit matched error-attention readouts using group-held source forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from expert_model import MODES, ErrorAttention, cadence_weights, calibrate, direct_features, mix
from fit_crossfit_experts import OUT as EXPERTS, NAMES, SEEDS
from fit_mixed_native import KEYS, packed, select
from fit_signed_state import inputs, readouts, schedule
from fit_temporal_coverage import old_bundles
from local_context_operator import SCALE
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "readout"
STEPS = (160, 480)
STATIC = ("expert_equal", "expert_oof", "expert_lead_oof")


def bind(bundle, models, static):
    a, e = bundle["features"][:2]
    rates = torch.as_tensor(bundle["rows"].rate.to_numpy(), device=models.device, dtype=torch.long)
    # A tiny amount of uniform mass keeps every logit trainable.
    prior = cadence_weights(0.999 * static + 0.001 / static.shape[1], rates)
    current = direct_features(bundle["features"], models)
    return (a, e, current, models, prior), rates


def train(fields, y, draws, mode, seed, path, stamp):
    path.mkdir(parents=True, exist_ok=True)
    rec = path / "receipt.json"
    if rec.exists():
        current = read_json(rec)
        assert current["definition"] == stamp and all(sha_file(path / k) == h for k, h in current["products"].items())
        assert read_json(path / "draws.json") == draws
        return current
    torch.manual_seed(seed)
    net = ErrorAttention().cuda()
    optimize = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.002)
    trace = []
    for step, idx in enumerate(draws, 1):
        values = [x[idx] for x in fields]
        result, latent, weights, novel = net(*values, mode)
        base = mix(values[3], values[4])
        if step == 1:
            assert (result - base).abs().max().item() < 1e-6
        loss = ((result - y[idx]) / SCALE).square()
        optimize.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .75)
        support = net.values.weight.grad.norm()
        if step == 2:
            assert (support.item() > 0) == (mode != "blank")
        optimize.step()
        record = (loss.mean(), loss[:, :, 0].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(),
                  (base - result).square().mean(), novel.square().mean(), latent.var(unbiased=False),
                  weights.std(unbiased=False), grad, support)
        trace.append([step, *torch.stack(record).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
    df = pd.DataFrame(trace, columns=["step", "mse", "first", "early5", "late5", "correction_energy", "free_energy",
                                      "state_variance", "weight_variation", "grad", "signed_support_grad"])
    assert np.isfinite(df.to_numpy()).all()
    df.to_csv(path / "trace.csv", index=False)
    write(path / "draws.json", draws)
    receipt = dict(definition=stamp, updates=len(trace), parameters=sum(p.numel() for p in net.parameters()),
                   products={p.name: sha_file(p) for p in path.iterdir() if p != rec})
    write(rec, receipt)
    return receipt


def restore(path, step):
    file = path / f"step{step}.pt"
    assert sha_file(file) == read_json(path / "receipt.json")["products"][file.name]
    system = ErrorAttention().cuda().eval()
    system.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return system


@torch.inference_mode()
def forecasts(model, fields, mode):
    values = [model(*b, mode) for b in zip(*(x.split(8) for x in fields))]
    output = torch.cat([v[0] for v in values])
    weights = torch.cat([v[2].mean((2, 3, 4)) for v in values])
    energy = torch.cat([v[3].square().mean((1, 2, 3, 4)) for v in values])
    return output, weights, energy


def run(seed):
    panels, encoded, data = load_panels()
    historical, older = old_bundles()
    block = packed((*encoded, historical))
    prior = EXPERTS / str(seed) / "receipt.json"
    packed_experts = read_json(prior)
    file = CACHE / packed_experts["forecast_cache"]
    assert sha_file(file) == packed_experts["forecast_sha256"] and not packed_experts["stored_true_targets"]
    expert = torch.load(file, map_location="cpu", weights_only=False)
    assert expert["definition"] == packed_experts["definition"] and expert["experts"] == list(NAMES)
    out = OUT / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    definition = out / "definition.json"
    config = dict(code=sha_file(__file__), model=sha_file(ROOT / "expert_model.py"), data=data, older=older,
                  experts=sha_file(prior), protocol=sha_file(ROOT / "EXPERT_PROTOCOL.md"),
                  seed=seed, steps=list(STEPS), modes=list(MODES))
    if definition.exists():
        assert read_json(definition) == config
    else:
        write(definition, config)

    results, weights, side, fits, source_stats = [], [], [], {}, []
    for fold, held in enumerate(FOLDS):
        each = expert["folds"][fold]
        assert each["fold"] == fold
        source = select(block, pd.DataFrame(each["sources"], columns=KEYS))
        assert set(source["rows"].group).isdisjoint(held)
        goals = source["y"]
        points = each["train_points"].cuda()
        schedule_rate = torch.as_tensor(source["rows"].rate.to_numpy(), device=goals.device)
        static, lead = calibrate(points, goals, schedule_rate)
        training, _ = bind(source, points, static)
        draws = schedule(source, list(range(len(goals))), seed + fold)
        side.extend(dict(fold=fold, rate=r+1, lead=t, **{n: float(w) for n, w in zip(NAMES, ent)})
                    for r in range(2) for t, ent in enumerate([static[r], *lead[r]]))

        predicted_source = mix(points, cadence_weights(static, schedule_rate))
        equal_source = points.mean(dim=1)
        gain = 1 - (predicted_source - goals).square().mean() / (equal_source - goals).square().mean()
        source_stats.append(dict(fold=fold, windows=len(goals), best_cadence_vs_equal_percent=100 * gain.item()))
        holdouts = []
        for scope, panel, bundle in zip(PANEL_NAMES, panels, encoded):
            _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
            archive = each["outer"][scope]
            idx = panel["rows"].iloc[ids][KEYS]
            assert idx.to_dict("records") == archive["keys"] and set(idx.file).isdisjoint(source["rows"].file)
            choices = archive["points"].cuda()
            feat = dict(features=tuple(v[ids] for v in bundle["features"]), rows=idx)
            design, rates = bind(feat, choices, static)
            metrics = inputs(panel, ids)
            separate = dict(zip(NAMES, choices.unbind(dim=1)))
            separate.update(expert_equal=choices.mean(dim=1),
                            expert_oof=mix(choices, cadence_weights(static, rates)),
                            expert_lead_oof=mix(choices, lead[rates - 1].transpose(1, 2).unsqueeze(-1).unsqueeze(-1)))
            for name, candidate in separate.items():
                results.extend(dict(r, scope=scope) for r in readouts(metrics, candidate, name, 0, seed, "numerical", fold))
            holdouts.append((scope, design, metrics, idx))
        for mode in MODES:
            tag = f"{fold}/{mode}"
            location = out / tag
            train(training, goals, draws, mode, seed, location, sha_file(definition))
            fits[tag] = sha_file(location / "receipt.json")
            for step in STEPS:
                net = restore(location, step)
                for scope, v, meta, idx in holdouts:
                    point, votes, energy = forecasts(net, v, mode)
                    name = "expert_" + mode
                    results.extend(dict(r, scope=scope) for r in readouts(meta, point, name, step, seed, "numerical", fold))
                    weights.append(idx.assign(scope=scope, fold=fold, checkpoint=step, arm=name,
                                              free_energy=energy.cpu().numpy(),
                                              **{n: votes[:, i].cpu().numpy() for i, n in enumerate(NAMES)}))
            print(seed, fold, mode, "expert readout complete", flush=True)
    rows = pd.DataFrame(results)
    rows = rows.assign(first=rows.mse.where(rows.lead.eq(1)), early5=rows.mse.where(rows.lead.le(5)),
                       late5=rows.mse.where(rows.lead.ge(16)))
    ids = ["scope", *KEYS, "arm", "checkpoint"]
    assert not rows.duplicated(ids + ["lead"]).any() and rows.groupby(ids).lead.nunique().eq(20).all()
    products = {"physical_leads.csv.gz": rows, "stack_weights.csv": pd.DataFrame(side),
                "weights_by_window.csv": pd.concat(weights, ignore_index=True), "source_mse.csv": pd.DataFrame(source_stats)}
    for name, table in products.items():
        table.to_csv(out / name, index=False, compression=GZIP if name.endswith(".gz") else None)
    write(out / "receipt.json", dict(definition=sha_file(definition), fits=fits, updates=len(fits) * STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0,
          products={name: sha_file(out / name) for name in products}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=SEEDS, default=42, type=int)
    run(cli.parse_args().seed)
