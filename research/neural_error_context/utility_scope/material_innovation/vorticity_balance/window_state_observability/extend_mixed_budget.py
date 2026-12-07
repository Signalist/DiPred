"""Test whether the training-origin and signed-support results survive 960 updates."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_larger_sources import OUT as ENDPOINTS
from fit_mixed_native import KEYS, packed, select
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_temporal_coverage import OUT as TEMPORAL, old_bundles
from local_context_operator import LocalContextOperator, SCALE
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds
from regime_data import CENTER

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "budget_seed42"
UPDATES = 960
SEED = 42
ARMS = ("expanded_signed", "expanded_blank", "mixed_signed", "mixed_blank")


def ordered_draws(rows, seed):
    files = {name: [part.sort_values("rate").index.tolist() for _, part in group.groupby("boundary")]
             for name, group in rows.groupby("file")}
    assert all(tuple(rows.loc[j, "rate"]) == (1, 2) for bins in files.values() for j in bins)
    rng = np.random.default_rng(seed)
    return [[i for f in rng.choice(sorted(files), 4, replace=False) for i in files[f][rng.integers(len(files[f]))]]
            for _ in range(UPDATES)]


def fit(source, draws, reference, arm, path, binding):
    mode = "solve_aligned" if arm.endswith("signed") else "solve_blank"
    path.mkdir(parents=True, exist_ok=True)
    recovery = path / "receipt.json"
    if recovery.exists():
        existing = read_json(recovery)
        assert existing["definition"] == binding and all(sha_file(path / k) == v for k, v in existing["products"].items())
        assert read_json(path / "draws.json") == draws
        return (restore(path, UPDATES), mode, existing["original_480_max_difference"],
                existing["original_480_max_forecast_rms_m_s"])
    torch.manual_seed(SEED)
    net = LocalContextOperator().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0008, weight_decay=.001)
    history = []
    parity = physical_parity = None
    for step, batch in enumerate(draws, 1):
        d, z = net(*(v[batch] for v in source["features"]), mode)
        y = source["c"][batch] + d
        if step == 1:
            assert torch.equal(y, source["c"][batch])
        loss = ((y - source["y"][batch]) / SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        state_grad = net.encoder[0].weight.grad.norm()
        if step == 2:
            assert (state_grad.item() > 0) == arm.endswith("signed")
        opt.step()
        if step == 480:
            original = restore(reference, step)
            parity = max((a - b).abs().max().item() for a, b in zip(net.parameters(), original.parameters()))
            ids = list(range(len(source["rows"])))
            with torch.no_grad():
                difference = (predict(net, source, ids, mode) - predict(original, source, ids, mode)).square()
                physical_parity = difference.mean((1, 2, 3, 4)).sqrt().max().item()
            assert np.isfinite(parity) and physical_parity < 1e-5, (arm, parity, physical_parity)
            del original
        values = (loss.mean(), loss[:, :, 0].mean(), loss[:, :, :5].mean(), loss[:, :, -5:].mean(),
                  d.square().mean(), z.var(), grad, state_grad)
        history.append([step, *torch.stack(values).detach().cpu().tolist()])
        if step in (480, UPDATES):
            torch.save(net.state_dict(), path / f"step{step}.pt")
    table = pd.DataFrame(history, columns=["step", "mse", "first", "early5", "late5", "increment_energy",
                                            "state_variance", "grad", "state_grad"])
    assert np.isfinite(table.to_numpy()).all() and parity is not None and physical_parity is not None
    table.to_csv(path / "train.csv", index=False)
    write(path / "draws.json", draws)
    write(recovery, dict(steps=len(history), definition=binding, original_480_max_difference=parity, original_480_max_forecast_rms_m_s=physical_parity,
          products={f.name: sha_file(f) for f in path.iterdir() if f != recovery}))
    return net.eval(), mode, parity, physical_parity


def paired(before, result):
    ab = before[before.checkpoint.eq(480) & before.arm.isin(ARMS)].assign(arm=lambda q: q.arm + "_480")
    refs = before[before.checkpoint.eq(0) & before.arm.isin((CENTER, "source_history"))]
    rows = pd.concat([ab, refs, result], ignore_index=True)
    pairs = [(arm, ref) for arm in ARMS for ref in (arm + "_480", CENTER, "source_history")]
    pairs.extend((("mixed_signed", "mixed_blank"), ("mixed_signed", "expanded_signed"),
                  ("mixed_blank", "expanded_blank"), ("expanded_signed", "expanded_blank")))
    measures = ("mse", "dynamic", "mean_field", "first", "early5", "late5", "lag1", "lag4")
    output = []
    for scope, dataset in rows.groupby("scope"):
        group = dataset.assign(clock=dataset.rate, label=dataset.arm).groupby(
            ["domain", "group", "file", "clock", "label"], as_index=False)[list(measures)].mean()
        for a, b in pairs:
            for metric in measures:
                bounds, n = grouped_bounds(group, metric, a, b)
                for row in compare(group, metric, a, b):
                    rate = row["rate"]
                    if row["domain"] != "macro":
                        output.append(dict(row, scope=scope, arm=a, reference=b, metric=metric, group_count=n,
                                           group_lo=bounds[0, rate], group_hi=bounds[1, rate]))
    return pd.DataFrame(output)


def run():
    panels, encoded, identity = load_panels()
    older, other = old_bundles()
    block = packed((*encoded, older))
    endpoints = ENDPOINTS / str(SEED)
    times = TEMPORAL / str(SEED)
    data = checked(endpoints, "source_counts.csv")
    origin = checked(times, "temporal_source.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    spec = OUT / "definition.json"
    binding = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "BUDGET_PROTOCOL.md"), data=identity,
                   older=other, endpoint=sha_file(endpoints / "receipt.json"), mixed=sha_file(times / "receipt.json"),
                   steps=UPDATES, seed=SEED)
    if spec.exists():
        assert read_json(spec) == binding
    else:
        write(spec, binding)
    results, fits, overs = [], {}, []
    for fold, held in enumerate(FOLDS):
        latest = origin[origin.fold.eq(fold) & origin.scope.eq("mixed")][KEYS].reset_index(drop=True)
        earlier = data[data.fold.eq(fold) & data.pool.eq("expanded")][KEYS].reset_index(drop=True)
        assert set(latest.file) == set(earlier.file)
        end = select(block, earlier)
        mix = select(block, latest)
        for arm in ARMS:
            source, directory = (mix, times) if arm.startswith("mixed") else (end, endpoints)
            location = f"{fold}/{arm}"
            ref = directory / location
            assert sha_file(ref / "receipt.json") == read_json(directory / "receipt.json")["fits"][location]
            draws = ordered_draws(source["rows"], SEED + fold)
            assert draws[:480] == read_json(ref / "order.json")
            model, mode, difference, prediction_rms = fit(source, draws, ref, arm, OUT / location, sha_file(spec))
            overs.append(dict(fold=fold, arm=arm, max_parameter_difference_480=difference,
                             max_forecast_rms_m_s_480=prediction_rms))
            fits[location] = sha_file(OUT / location / "receipt.json")
            for scope, panel, values in zip(PANEL_NAMES, panels, encoded):
                _, ids = fold_arrays(panel["rows"].to_dict("records"), held)
                assert set(panel["rows"].iloc[ids].file).isdisjoint(latest.file)
                prediction = predict(model, values, ids, mode)
                results.extend(dict(row, scope=scope) for row in readouts(
                    inputs(panel, ids), prediction, arm, UPDATES, SEED, "numerical", fold))
            print(fold, arm, "verified previous prefix; extended fit complete", flush=True)
    r = pd.DataFrame(results)
    r = r.assign(first=r.mse.where(r.lead.eq(1)), early5=r.mse.where(r.lead.le(5)), late5=r.mse.where(r.lead.ge(16)))
    names = ["scope", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not r.duplicated(names + ["lead"]).any() and r.groupby(names).lead.nunique().eq(20).all()
    r.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(overs).to_csv(OUT / "training_prefix_parity.csv", index=False)
    scores = paired(checked(times, "physical_leads.csv.gz"), r)
    scores.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(definition=sha_file(spec), code=sha_file(__file__), fits=fits,
          updates=len(fits)*UPDATES, training_prefix_replay_updates=len(fits)*480,
          new_confirmation_opened=0, new_native_denoises=0,
          products={p.name: sha_file(p) for p in OUT.iterdir() if p.is_file() and p.name != "receipt.json"}))
    print(scores.query("rate==0 & metric=='mse' & arm=='mixed_signed'")
          [["scope", "reference", "effect_pct", "file_lo", "file_hi"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
