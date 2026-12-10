"""Fit a matched linear probe of observable signed corrections and measure exact physical utility."""
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_coverage import records
from ridge_data import FOLDS, fold_arrays
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from train_prefix import configure
from utility_data import ROOT, backtest, banks

OUT = ROOT / "probe"
FIT_ARMS = ("motion", "magnitude", "signed", "misaligned")
DIRECTIONS = ("native_aware", "strict_history", "shifted_direction")
ANCHOR = "ordinary_ridge"
PENALTY = .10


def tiles(field):
    n, c, t, h, w = field.shape
    assert (c, h, w) == (2, 32, 64) and t % 4 == 0
    return field.reshape(n, c, t // 4, 4, 4, 8, 8, 8).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(n, t // 4, 4, 8, -1)


def untile(values):
    n, blocks = values.shape[:2]
    return values.reshape(n, blocks, 4, 8, 2, 4, 8, 8).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(n, 2, blocks * 4, 32, 64)


def dot(a, b):
    return (a * b).mean(-1)


def norm(a):
    return dot(a, a).clamp_min(1e-18).sqrt()


def unit(a):
    return a / norm(a).unsqueeze(-1)


def center(x):
    return x - x.mean(dim=2, keepdim=True)


def project(a, *basis):
    for v in basis:
        a = a - dot(a, v).unsqueeze(-1) * v
    return a


def align(e, d, magnitude=False):
    z = e.unsqueeze(1)
    p = d.unsqueeze(2)
    if magnitude:
        z, p = z.abs(), p.abs()
    terms = dot(unit(z), unit(p))
    return terms.movedim(2, -1)


def design(p, field, support, rates, mode):
    n = len(field)
    shape = (n, field.shape[1], 4, 8, 1)
    x = p["x"].double()
    slow = tiles(x[:, :, 4:] - x[:, :, :-4]).square().mean((1, 4)).sqrt()
    variety = tiles(center(x)).square().mean((1, 4)).sqrt()
    norms = norm(support).movedim(1, -1)
    norm_context = norms.unsqueeze(1).expand(-1, shape[1], -1, -1, -1)
    time = torch.linspace(.2, 1, shape[1], device=field.device, dtype=field.dtype)[None, :, None, None, None].expand(shape)
    cadence = rates.double()[:, None, None, None, None].expand(shape)
    obs_energy = torch.stack((slow, variety), -1).log1p()[:, None].expand(-1, shape[1], -1, -1, -1)
    core = torch.cat((obs_energy, (100 * norm(field)).log1p().unsqueeze(-1), time, cadence), dim=-1)
    if mode == "motion":
        return torch.cat((core, torch.zeros_like(norm_context), torch.zeros_like(norm_context)), dim=-1)
    if mode == "misaligned":
        support = support.roll((2, 4), dims=(2, 3))
    strength = (100 * norm_context).log1p()
    relation = align(support, field, magnitude=mode == "magnitude")
    if mode == "misaligned":
        # Preserve the true RMS at each output tile while displacing only the signed relation.
        assert relation.shape == strength.shape
    return torch.cat((core, strength, relation), dim=-1)


@torch.inference_mode()
def material(panel, helper):
    x, ref = panel["x"], panel["refs"]
    parts = [backtest(x[i:i+8], helper) for i in range(0, len(x), 8)]
    past = tiles(torch.cat(parts).double())
    base = ref[ANCHOR].double()
    first = unit(tiles(center(ref["strong_state_history"].double() - base)))
    second = unit(project(tiles(center(ref["persistence"].double() - base)), first))
    extra = tiles(center((ref["full"] - ref["strict_full"]).double()))
    h = tiles(center((ref["strict_full"] - ref["strong_state_history"]).double()))
    full = project(extra, first, second)
    hist = project(h, first, second)
    shuffled = project(full.roll((2,4), dims=(2,3)), first, second)
    shuffled = unit(shuffled) * norm(full).unsqueeze(-1)
    assert (dot(full, first).abs().max() < 1e-8 and dot(hist, second).abs().max() < 1e-8)
    delta = {k: v for k, v in zip(DIRECTIONS, (full, hist, shuffled))}
    rates = torch.as_tensor(panel["rows"].rate.to_numpy(), device=x.device)
    inputs = {(d, a): design(panel, values, past, rates, a)
              for d, values in delta.items() for a in FIT_ARMS if d == "native_aware" or a == "signed"}
    assert all(torch.isfinite(v).all() for v in inputs.values())
    e = tiles(panel["y"].double() - base)
    return dict(base=base, error=e, direction=delta, features=inputs,
                action={k: dot(e, unit(v)) for k, v in delta.items()})


def solve(x, y):
    v = x.flatten(0, -2)
    z = y.flatten()
    mu = v.mean(0)
    dev = v.std(0, unbiased=False).clamp_min(1e-7)
    u = (v - mu) / dev
    reg = torch.eye(u.size(1), dtype=u.dtype, device=u.device) * PENALTY
    matrix = u.T @ u / len(u) + reg
    beta = torch.linalg.solve(matrix, u.T @ (z - z.mean()) / len(u))
    return mu, dev, beta, z.mean()


def predict(material, ids, plan, parameters):
    field = material["direction"][plan[0]][ids]
    features = material["features"][plan][ids]
    mu, dev, beta, bias = parameters
    raw = (features - mu) / dev @ beta + bias
    energy = norm(field)
    beta_ = torch.maximum(torch.minimum(raw, energy), -energy)
    return material["base"][ids] + untile(unit(field) * beta_.unsqueeze(-1))


def bounds(panel, result, scope):
    q = panel["rows"]
    observed = []
    perp = result["error"]
    base = result["base"]
    true = panel["y"].double()
    d = panel["refs"]["full"].double()
    for i, row in q.iterrows():
        e, c = perp[i], (d[i] - true[i]).square().mean()
        before = e.square().mean()
        fields = dict(cohort=scope, file=row.file, group=row.group, boundary=row.boundary, rate=row.rate,
                      ridge_mse=before.item(), full_mse=c.item(), ideal_choice=min(before, c).item())
        for name, a in result["direction"].items():
            v = a[i]
            align = dot(e, unit(v))
            rms = norm(v)
            # The window coefficient acts on the raw direction; the block oracle fits each local velocity coefficient.
            coeff = (dot(e, v).mean() / rms.square().mean().clamp_min(1e-15)).clamp(-1, 1)
            one = (e - coeff * v).square().mean()
            cap = torch.maximum(torch.minimum(align, rms), -rms)
            spatial = (e - unit(v) * cap.unsqueeze(-1)).square().mean()
            fields.update({f"{name}_window": one.item(), f"{name}_tile": spatial.item()})
        torch.testing.assert_close(before, (true[i] - base[i]).square().mean())
        observed.append(fields)
    return observed


def physical(panel, indices, preds, tag, fold):
    rows = [dict(panel["rows"].iloc[i], case=str(panel["rows"].iloc[i]["group"]),
                 actual_dt_s=panel["rows"].iloc[i]["dt"], source_equivalent_dt_s=panel["rows"].iloc[i]["dt"])
            for i in indices]
    y = panel["y"][indices].cpu()
    batch = SimpleNamespace(rows=rows, target=y, mask=torch.ones_like(y[:, 0], dtype=torch.bool))
    return [dict(v, panel=tag, fold=fold) for a, pred in preds.items()
            for v in records(batch, pred.cpu().float(), "piv_signed_utility", a, 0, 42)]


def score(raw):
    checks = [(f"native_aware_{name}", ANCHOR) for name in FIT_ARMS]
    checks += [("native_aware_signed", r) for r in ("native_aware_motion", "native_aware_magnitude",
                "native_aware_misaligned", "strict_history_signed", "shifted_direction_signed", "full",
                "strong_state_history", "simple_refit", "native", "strong_direct", "empirical")]
    by_file = ["panel", "domain", "file", "group", "clock", "label"]
    common = raw[(raw.rate.eq(1) & raw.lead.mod(2).eq(0)) | (raw.rate.eq(2) & raw.lead.le(10))]
    result = []
    for name, frame, use in (("full", raw, METRICS), ("common", common, ("mse",))):
        panel = frame.assign(clock=frame.rate, label=frame.arm).groupby(by_file, as_index=False)[list(use)].mean()
        for tag, folds in panel.groupby("panel"):
            for arm, ref in checks:
                for metric in use:
                    confidence, groups = grouped_bounds(folds, metric, arm, ref)
                    for row in compare(folds, metric, arm, ref):
                        if row["domain"] == "macro":
                            continue
                        i = row["rate"]
                        result.append(dict(panel=tag, view=name, arm=arm, reference=ref, metric=metric, groups=groups,
                                           group_lo=confidence[0, i], group_hi=confidence[1, i], **row))
    return pd.DataFrame(result)


def main(only):
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data, source, helper = banks()
    features = {k: material(v, helper) for k, v in data.items()}
    diag = pd.DataFrame([r for name in data for r in bounds(data[name], features[name], name)])
    diag.to_csv(OUT / "oracle_windows.csv", index=False)
    q = diag.groupby(["cohort", "file", "rate"]).mean(numeric_only=True).groupby(level=["cohort", "rate"]).mean()
    q = q[[c for c in q.columns if c.endswith("tile") or c.endswith("window") or c == "ideal_choice"]].div(q.ridge_mse, axis=0)
    q = 100 * (1 - q).groupby(level="cohort").mean()
    q.to_csv(OUT / "oracle_summary.csv")
    print(q.round(5).to_string(), flush=True)
    if only:
        return
    plans = tuple(features["old"]["features"])
    old = data["old"]
    train = features["old"]
    records_ = []
    tasks = [("old", i, *fold_arrays(old["rows"].to_dict("records"), groups)) for i, groups in enumerate(FOLDS)]
    tasks.append(("expanded", -1, list(range(len(train["base"]))), list(range(len(data["expanded"]["x"])))))
    for tag, fold, fit, held in tasks:
        proposals = {k: p[held] for k, p in data[tag]["refs"].items()}
        for plan in plans:
            params = solve(train["features"][plan][fit], train["action"][plan[0]][fit])
            proposals["_".join(plan)] = predict(features[tag], held, plan, params)
        records_.extend(physical(data[tag], held, proposals, tag, fold))
    raw = pd.DataFrame(records_)
    keys = ["panel", "file", "boundary", "rate", "arm"]
    assert not raw.duplicated(keys + ["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    summary = score(raw)
    summary.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), protocol=sha_file(ROOT / "PROTOCOL.md"),
          loader=sha_file(ROOT / "utility_data.py"), archives=source, folds=[list(g) for g in FOLDS],
          fit_actions=[list(a) for a in plans], penalty=PENALTY, solves=len(tasks)*len(plans),
          new_native_denoises=0, new_confirmation_opened=0, products={
              p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    print(summary.query("rate==0 & view=='full' & metric=='mse'")[["panel", "arm", "reference", "effect_pct",
           "group_lo", "group_hi"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-oracles", action="store_true")
    main(parser.parse_args().only_oracles)
