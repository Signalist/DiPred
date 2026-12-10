"""Score the full physical forecasts, orthogonal corrections and matched controls."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from fit_local import SCREEN, data_step, load_model
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import MODES, initial_fraction, load_pool
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR


KEYS = ["role", "domain", "file", "rate", "seed", "arm"]
COMPETITORS = ("native", "simple_refit", "strong_direct", "strong_H", "strong_state_history",
               "ordinary_logit", "ordinary_ridge", "empirical", "adapt_matrix", "fixed_history", "fixed_combo",
               "constant", *MODES, "pair_at_fitted", "local_same_weight_displaced")
LABELS = dict(native="Native DiPred", fixed_history="Frozen history", fixed_combo="Frozen ordinary combination",
              global_lead="Global by lead", local_static="Static local", local_dynamic="Dynamic local",
              displaced="Displaced local", pair_only="Refit forecasting pair")


def details(meta, name, pred, y, h, pair, free, weight):
    base = physical_rows(meta, name, pred, y, h)
    q = (pred - h).square().mean((1, 3, 4))
    inner = ((pred - h) * (y - h)).mean((1, 3, 4))
    e = pair.square().mean((1, 3, 4))
    c = free.square().mean((1, 3, 4))
    align = (pair * free).mean((1, 3, 4))
    g = weight.mean((1, 3, 4))
    variance = weight.var((3, 4)).mean(1)
    z = torch.stack((q, inner, e, c, align, g, variance), -1).flatten(0, 1).tolist()
    columns = ("lead_energy", "lead_dot", "pair_energy", "free_energy", "pair_free_dot",
               "ordinary_fraction", "gate_spatial_variance")
    return [dict(r, **dict(zip(columns, line))) for r, line in zip(base, z)]


def displaced_gate(model, field, context, h, combo, free):
    latent, _ = model.latent(field, context)
    tiles = F.avg_pool3d(latent, (1, 4, 4)).roll((1, 2), dims=(-2, -1))
    occupancy = model.pair(tiles).float().sigmoid().repeat_interleave(8, -2).repeat_interleave(8, -1)
    pair = occupancy * (combo - h)
    return h + pair + free, pair, occupancy


@torch.inference_mode()
def evaluate(pool, meta, fitted):
    rows = []
    for j in range(0, len(meta), 12):
        ids = slice(j, j + 12)
        f, s, h, combo, y = data_step(pool, ids, "local_dynamic")
        zero = torch.zeros_like(h)
        alpha_zero = torch.zeros_like(h[:, :1])
        for seed, items in fitted.items():
            headers = [dict(row, seed=seed) for row in meta.iloc[ids].to_dict("records")]
            rows.extend(details(headers, "fixed_history", h, y, h, zero, zero, alpha_zero))
            rows.extend(details(headers, "fixed_combo", combo, y, h, combo - h, zero, alpha_zero + 1.))
            frac = initial_fraction()
            shift = frac * (combo - h)
            rows.extend(details(headers, "constant", h + shift, y, h, shift, zero, alpha_zero + frac))
            for arm, (model, _) in items.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, alpha, pair, extra, _ = model(f, s, h, combo)
                rows.extend(details(headers, arm, pred, y, h, pair, extra, alpha))
                if arm == "local_dynamic":
                    rows.extend(details(headers, "pair_at_fitted", h + pair, y, h, pair, zero, alpha))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        changed, shifted, a = displaced_gate(model, f, s, h, combo, extra)
                    rows.extend(details(headers, "local_same_weight_displaced", changed, y, h, shifted, extra, a))
    count = len(meta) * 20
    assert len(rows) == count * sum(3 + len(a) + (2 if "local_dynamic" in a else 0) for a in fitted.values())
    return pd.DataFrame(rows)


def plots(data, root):
    per_sample = data.groupby(KEYS + ["lead"]).mse.mean()
    curves = per_sample.groupby(level=["domain", "rate", "seed", "arm", "lead"]).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    for (domain, rate), group in curves.groupby(["domain", "rate"]):
        if domain in ("source", CYLINDER):
            lines = group[group.arm.isin(LABELS)].groupby(["lead", "arm"]).mse.mean().unstack("arm")
            render(lines, {k: a for k, a in LABELS.items() if k in lines}, root / f"{domain}_r{rate}")


def reports(raw, root):
    assert not raw.duplicated(IDS + ["arm", "lead", "seed"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    refs = pd.read_csv(PRIOR, low_memory=False)
    refs = refs[refs.arm.isin(REFS) & refs.seed.eq(42)].drop(columns="seed")
    identity = IDS + ["lead"]
    current = raw[raw.arm.eq("fixed_combo")]
    old = refs[refs.arm.eq("ordinary_logit")]
    merged = current.merge(old[identity + ["mse"]], on=identity, validate="many_to_one")
    assert len(merged) == len(current) and (merged.mse_x - merged.mse_y).abs().max() < 2e-8
    data = pd.concat([raw, current[identity + ["seed"]].merge(refs, on=identity, validate="many_to_many")])
    items = ["mse", "mean_field", "dynamic", "lag1", "lag4", "dot", "energy", "fluctuation", "fluct_corr",
             "pair_energy", "free_energy", "pair_free_dot", "ordinary_fraction", "gate_spatial_variance"]
    group = data.groupby(KEYS)[items].mean()
    for name, mask in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16))):
        group[name] = data[mask].groupby(KEYS).mse.mean()
    f = group.reset_index()
    f.to_csv(root / "files.csv.gz", index=False)
    out = []
    for seed, block in f.groupby("seed"):
        cyl = block[block.domain.eq(CYLINDER)]
        groups = [("all_domains", block), *block.groupby("domain"),
                  *((f"cylinder_rate{r}", v) for r, v in cyl.groupby("rate"))]
        for region, rows in groups:
            names = set(rows.arm)
            for a in (*MODES, "pair_at_fitted", "local_same_weight_displaced"):
                if a not in names:
                    continue
                for b in COMPETITORS:
                    if b == a or b not in names:
                        continue
                    tested = rows[rows.arm.isin((a, b))]
                    metrics = METRICS if a in ("local_dynamic", "local_static") else ("mse", "lag1", "late5")
                    for m in metrics:
                        if v := paired(tested, m, "arm", a, b):
                            out.append(dict(seed=seed, cohort=region, arm=a, reference=b, metric=m, **v))
    pd.DataFrame(out).to_csv(root / "paired.csv", index=False)
    plots(data, root)


def main(a):
    device()
    native_defaults()
    pool, frame, note = load_pool(VALID)
    assert len(frame) == 372 and frame.groupby(["domain", "file"]).ngroups == 63
    assert not any(pool[k].isnan().any() for k in ("x", "y", "h", "combo"))
    fit = {n: {k: load_model(a.output, n, k) for k in MODES if (a.output / str(n) / f"{k}.pt").is_file()}
           for n in a.seeds}
    assert all(fit.values())
    raw = evaluate(pool, frame, fit)
    reports(raw, a.output)
    (a.output / "scores.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), prior=digest(PRIOR), data=note, rows=len(raw),
        new_native_calls_during_score=0, seeds=a.seeds,
        weights={f"{i}_{k}": meta["weight"] for i, models in fit.items() for k, (_, meta) in models.items()},
    ), indent=2) + "\n")
    print("Scored", len(raw), "complete physical-lead rows.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    main(p.parse_args())
