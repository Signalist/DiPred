"""Recover signed velocity alignment and boundary errors from frozen forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from calibrated_centers import calibrated_panels
from fit_calibrated_deformation import Head, OUT as FIRST
from fit_calibrated_free import OUT as FREE, SEEDS
from measured_free_transfer import OUT as MEASURED, PACK, paths
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostic"
SEGMENTS = dict(full=range(1, 21), first=(1,), early=range(1, 6), middle=range(6, 16), late=range(16, 21))
TERMS = ("baseline", "alignment", "energy", "reversed_alignment", "base_step_energy", "truth_step_energy",
         "new_step_energy", "base_step_mse", "new_step_mse")


def measure(x, y, base, forecast):
    error = y - base
    delta = forecast - base
    boundary = x[:, :, -1:]
    y_step = torch.diff(y, dim=2, prepend=boundary)
    base_step = torch.diff(base, dim=2, prepend=boundary)
    new_step = torch.diff(forecast, dim=2, prepend=boundary)
    values = (error.square(), 2 * error * delta, delta.square(), 2 * error * delta.flip((2,)),
              base_step.square(), y_step.square(), new_step.square(),
              (y_step - base_step).square(), (y_step - new_step).square())
    terms = torch.stack([v.mean((1, 3, 4)) for v in values], dim=2).cpu().numpy()
    actual = (y - forecast).square().mean((1, 3, 4)).cpu().numpy()
    np.testing.assert_allclose(actual, terms[..., 0] - terms[..., 1] + terms[..., 2], rtol=5e-5, atol=1e-8)
    return terms


def entry(values, rows, seed, role):
    return [dict(role=role, file=row["file"], group=row["group"], boundary=row["boundary"],
                 rate=row["rate"], seed=seed, lead=t + 1, **dict(zip(TERMS, line)))
            for row, series in zip(rows, values) for t, line in enumerate(series)]


def load_head(seed):
    folder = FIRST / "free_field" if seed == 42 else FREE / str(seed) / "free_field"
    stamp = read_json(folder / "receipt.json")
    weight = folder / "step640.pt"
    assert sha_file(weight) == stamp["products"][weight.name]
    head = Head().cuda().eval().requires_grad_(False)
    head.load_state_dict(torch.load(weight, map_location="cuda", weights_only=True))
    return head


@torch.inference_mode()
def numeric():
    result = []
    for role, panel in calibrated_panels().items():
        if role == "sim_fit":
            continue
        for seed in SEEDS:
            head = load_head(seed)
            for start in range(0, len(panel["rows"]), 8):
                rows = panel["rows"][start:start + 8]
                section = slice(start, start + len(rows))
                x = panel["x"][section].cuda()
                y = panel["y"][section].cuda()
                base = panel["calibrated"][0, section].cuda()
                h = panel["refs"]["fixed_H"][section].cuda()
                b = panel["refs"]["native"][section].cuda()
                rate = torch.tensor([r["rate"] for r in rows], device=x.device)
                delta, _ = head(x, base, b, h, rate, "free_field")
                result.extend(entry(measure(x, y, base, base + delta), rows, seed, role))
    return result


def measured_cache():
    observed, target, _, lock = paths()
    prompt = torch.load(observed, map_location="cpu", weights_only=False)
    assert sha_file(target) == lock["tensor"]
    y = torch.load(target, map_location="cpu", weights_only=True)["y"]
    receipt = read_json(MEASURED / "issue.json")
    assert receipt["tensor"] == sha_file(PACK)
    data = torch.load(PACK, map_location="cpu", weights_only=False)
    assert data["rows"] == prompt["rows"] and len(y) == len(data["rows"]) == receipt["windows"]
    return prompt["x"], y, data


@torch.inference_mode()
def measured():
    x, y, data = measured_cache()
    rows = data["rows"]
    result = []
    for seed in SEEDS:
        for start in range(0, len(rows), 8):
            section = slice(start, start + 8)
            parts = (x[section], y[section], data["refs"]["motion_point"][section], data["pred"][f"free_field/{seed}"][section])
            result.extend(entry(measure(*(a.cuda() for a in parts)), rows[section], seed, "measured"))
    return result


def metric(t):
    mse, align, energy, reversed_align, base_step, target_step, forecast_step, old_step, new_step = np.moveaxis(t, -1, 0)
    return {
        "alignment_pct": 100 * align / mse,
        "energy_pct": 100 * energy / mse,
        "gain_pct": 100 * (align - energy) / mse,
        "reversed_gain_pct": 100 * (reversed_align - energy) / mse,
        "signed_cosine": align / (2 * np.sqrt(mse * energy)),
        "optimal_shared_scale": align / (2 * energy),
        "base_step_energy": base_step,
        "target_step_energy": target_step,
        "forecast_step_energy": forecast_step,
        "increment_mse_gain_pct": 100 * (1 - new_step / old_step),
    }


def summarize(g, seed):
    files = g.groupby(["group", "file", "rate"])[list(TERMS)].mean().unstack("rate")
    packed = files.to_numpy().reshape(len(files), len(TERMS), 2).transpose(0, 2, 1)
    assert np.isfinite(packed).all()
    membership = files.index.get_level_values("group").to_numpy()
    groups = np.unique(membership)
    rng = np.random.default_rng(seed)
    group_sizes = np.stack([(membership == group).astype(int) for group in groups], axis=0)
    totals = np.einsum("gf,frm->grm", group_sizes, packed)
    group_draws = rng.integers(0, len(groups), (2400, len(groups)))
    by_group = totals[group_draws].sum(1) / group_sizes.sum(1)[group_draws].sum(1)[:, None, None]
    values = metric(packed.mean(0))
    draws = metric(by_group)
    for i in (-1, 0, 1):
        out = {"rate": i + 1, "files": len(files), "groups": len(groups)}
        for name in values:
            point = values[name].mean() if i == -1 else values[name][i]
            distribution = draws[name].mean(1) if i == -1 else draws[name][:, i]
            out.update({name: point, name + "_lo": np.quantile(distribution, .025),
                        name + "_hi": np.quantile(distribution, .975)})
        yield out


def report(raw):
    tables = []
    for segment, leads in tuple(SEGMENTS.items()) + (("common", ()),):
        g = raw[raw.lead.isin(leads)] if leads else raw[
            (raw.rate.eq(1) & raw.lead.mod(2).eq(0)) | (raw.rate.eq(2) & raw.lead.le(10))]
        for role, rows in g.groupby("role"):
            packed_windows = rows.groupby(["group", "file", "rate", "boundary", "seed"])[list(TERMS)].mean()
            energy = packed_windows.energy.clip(lower=1e-15)
            coeff = (packed_windows.alignment / (2 * energy)).clip(lower=0, upper=1)
            window = packed_windows.assign(best_positive=coeff * packed_windows.alignment - coeff.pow(2) * energy)
            by_file = window.groupby(["file", "rate"])[["baseline", "best_positive"]].mean().groupby("rate").mean()
            oracle = (100 * by_file.best_positive / by_file.baseline)
            for line in summarize(rows, seed=862):
                r = line["rate"]
                tables.append(dict(role=role, segment=segment,
                                   window_positive_oracle_pct=oracle.mean() if r == 0 else oracle.loc[r],
                                   **line))
    return pd.DataFrame(tables)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    frame = pd.DataFrame(numeric() + measured())
    keys = ["role", "file", "boundary", "rate", "seed"]
    assert not frame.duplicated(keys + ["lead"]).any()
    assert frame.groupby(keys).lead.nunique().eq(20).all()
    frame.to_csv(OUT / "increments.csv.gz", index=False, compression=GZIP)
    summary = report(frame)
    summary.to_csv(OUT / "summary.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
          numeric=sha_file(FREE / "receipt.json"), measured=sha_file(MEASURED / "receipt.json"),
          rows=len(frame), new_native_denoises=0, new_confirmation_opened=0,
          products={p.name: sha_file(p) for p in OUT.iterdir() if p.suffix != ".json"}))
    show = ["role", "segment", "files", "groups", "gain_pct", "alignment_pct", "energy_pct",
            "signed_cosine", "optimal_shared_scale", "window_positive_oracle_pct", "increment_mse_gain_pct"]
    print(summary.query("rate==0")[show].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
