"""Score the observed-coverage models and exact file-paired contrasts."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER, HERE
from kinematics_data import device, digest, physical
from lead_data import fields, identity
from observation_profile import distance, observed_ctx, profile, standardize
from readout_data import VALID, frozen_state
from score_calibrator import METRICS, REFS
from score_differential import trace
from score_directions import IDS, PRIOR
from score_leads import model


GROUP = ["fold", "role", "domain", "file", "rate", "seed", "arm"]
DISPLAY = {
    "native": "Native",
    "simple_refit": "SimpleRes",
    "frozen_center": "Frozen strong state",
    "prior_prefix": "Prior prefix, all conditions",
    "near_zero": "Nearby conditions, matched count",
    "blocked_zero": "Excluded nearby conditions",
    "blocked_coverage": "Excluded, observed coverage",
    "blocked_activity": "Excluded, observed activity",
    "blocked_contiguous": "Excluded, contiguous observation banks",
}


def models(root, seeds):
    result = []
    for parent in sorted(root.glob("gap*")):
        note = json.loads((parent / "selection.json").read_text())
        bank_path = parent / "observed_banks.pt"
        assert note["banks"] == digest(bank_path)
        packed = torch.load(bank_path, map_location="cuda")
        for seed in seeds:
            for path in sorted(parent.glob(f"*_{seed}")):
                label = json.loads((path / "profile.json").read_text())["feature"]
                net, weight = model(path, "prefix")
                result.append((note, packed, label, net, weight, seed))
    assert result
    return result


def covariates(context, bank, mode):
    v = context[..., :19]
    raw = torch.stack([distance(v, b) for b in bank["banks"]]).mean(0)
    reference = dict(banks=bank["banks"], normalization=bank["activity" if mode == "activity" else "coverage"])
    if mode in ("coverage", "history", "displaced"):
        values = raw.roll((1, 2), dims=(1, 2)) if mode == "displaced" else raw
        x = standardize(values, reference["normalization"])
    else:
        x = profile(context, mode, reference)
    measures = torch.stack((raw[..., 0].mean((1, 2)), raw[..., 1].mean((1, 2)),
                            context[..., 16].mean((1, 2))), -1).cpu().numpy()
    return x, measures


def baseline(raw):
    index = raw[raw.arm.eq("frozen_center")][IDS + ["lead", "fold", "seed"]]
    old = pd.read_csv(PRIOR, low_memory=False)
    old = old[old.arm.isin(REFS) & old.seed.eq(42)].drop(columns="seed")
    prior_path = HERE.parent / "lead_conditioned" / "budget1200" / "all_42" / "physical_leads.csv.gz"
    prev = pd.read_csv(prior_path)
    prev = prev[prev.arm.eq("prefix")].assign(arm="prior_prefix").drop(columns="seed")
    return index.merge(pd.concat((old, prev), ignore_index=True), on=IDS + ["lead"], validate="many_to_many")


def summarize(raw, root):
    columns = ["mse", "dynamic", "mean_field", "lag1", "lag4", "energy", "dot", "fluctuation",
               "fluct_corr", "coverage_distance", "activity_level"]
    windows = raw.groupby(GROUP)[columns].mean()
    for key, mask in (("first", raw.lead.eq(1)), ("early5", raw.lead.le(5)), ("late5", raw.lead.ge(16))):
        windows[key] = raw[mask].groupby(GROUP).mse.mean()
    table = windows.reset_index()
    table.to_csv(root / "files.csv.gz", index=False)
    numeric = raw[raw.domain.eq(CYLINDER)]
    common = (numeric.rate.eq(1) & numeric.lead.mod(2).eq(0)) | (numeric.rate.eq(2) & numeric.lead.le(10))
    sets = [("full", table, METRICS),
            ("common", numeric[common].groupby(GROUP).mse.mean().reset_index(), ("mse",)),
            ("other", numeric[~common].groupby(GROUP).mse.mean().reset_index(), ("mse",))]
    records = []
    for segment, frame, metrics in sets:
        groups = [(domain, v) for domain, v in frame.groupby("domain")]
        data = frame[frame.domain.eq(CYLINDER)]
        groups += [(f"rate{rate}", v) for rate, v in data.groupby("rate")]
        groups += [(f"gap{fold}", v) for fold, v in data.groupby("fold")]
        groups += [(f"gap{fold}_rate{rate}", v) for (fold, rate), v in data.groupby(["fold", "rate"])]
        for label, subset in groups:
            known = set(subset.arm)
            for arm in ("near_zero", "blocked_zero", "blocked_coverage", "blocked_activity", "blocked_contiguous",
                        "blocked_history", "blocked_displaced"):
                if arm not in known:
                    continue
                for ref in [*DISPLAY, "strong_H", "strong_direct", "ordinary_logit", "empirical",
                            "blocked_history", "blocked_displaced"]:
                    if ref == arm or ref not in known:
                        continue
                    for metric in metrics:
                        result = paired(subset, metric, "arm", arm, ref)
                        if result:
                            records.append(dict(segment=segment, cohort=label, arm=arm, reference=ref,
                                                metric=metric, **result))
    pd.DataFrame(records).to_csv(root / "paired.csv", index=False)
    curves = numeric.groupby(GROUP + ["lead"]).mse.mean().groupby(
        level=["role", "domain", "rate", "arm", "seed", "lead"]).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    for rate, part in curves.groupby("rate"):
        risk = part.groupby(["lead", "arm"]).mse.mean().unstack("arm")
        render(risk, {k: v for k, v in DISPLAY.items() if k in risk}, root / f"cylinders_rate{rate}")
    stats = table[(table.domain.eq(CYLINDER)) & table.arm.isin(("near_zero", "blocked_zero", "frozen_center"))]
    pivot = stats.pivot(index=["fold", "role", "domain", "file", "rate", "seed"], columns="arm",
                        values=["mse", "coverage_distance", "activity_level"])
    out = pd.DataFrame({
        "coverage_gap": pivot["coverage_distance"]["blocked_zero"] - pivot["coverage_distance"]["near_zero"],
        "coverage_blocked": pivot["coverage_distance"]["blocked_zero"],
        "observed_activity": pivot["activity_level"]["blocked_zero"],
        "mse_penalty": (pivot["mse"]["blocked_zero"] - pivot["mse"]["near_zero"]) / pivot["mse"]["frozen_center"],
        "excess_over_center": pivot["mse"]["blocked_zero"] / pivot["mse"]["frozen_center"] - 1.,
    }).reset_index()
    if out.coverage_gap.notna().all():
        out.to_csv(root / "coverage_by_file.csv", index=False)
        assoc = []
        for rate, block in [(0, out), *list(out.groupby("rate"))]:
            per_file = block.groupby(["fold", "file"]).mean(numeric_only=True)
            for target in ("mse_penalty", "excess_over_center"):
                for key in ("coverage_gap", "coverage_blocked", "observed_activity"):
                    assoc.append(dict(rate=rate, files=len(per_file), target=target, covariate=key,
                                      spearman=per_file[key].corr(per_file[target], method="spearman")))
        pd.DataFrame(assoc).to_csv(root / "coverage_association.csv", index=False)


@torch.inference_mode()
def run(root, seeds, reference=None):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    live = models(root, seeds)
    rows = []
    frozen = frozen_state()
    for role in VALID:
        for meta, center, truth, scale, (u, v), (whole, pure, local, only) in fields(role, frozen):
            for fold in sorted({m[0]["fold"] for m in live}):
                configs = [m for m in live if m[0]["fold"] == fold]
                query = set(configs[0][0]["query_files"])
                ids = [i for i, r in enumerate(meta) if (r["domain"] == CYLINDER and r["file"] in query)
                       or r["domain"] == "source"]
                if not ids:
                    continue
                a, b = physical(center[ids]), physical(truth[ids])
                zero = torch.zeros_like(a)
                if reference is None:
                    for seed in seeds:
                        out = [dict(meta[i], fold=fold, seed=seed) for i in ids]
                        rows.extend(trace(out, "frozen_center", a, b, a, zero, zero))
                cache = {}
                for note, bank, mode, net, _, seed in configs:
                    key = note["design"], mode
                    if key not in cache:
                        cache[key] = covariates(whole[ids], bank, mode)
                    cf, measure = cache[key]
                    c = whole[ids] if mode != "history" else pure[ids]
                    f = local[ids] if mode != "history" else only[ids]
                    z, _ = net(observed_ctx(c, cf), f, scale[ids], 0)
                    delta = physical(z[..., 0, None] * u[ids] + z[..., 1, None] * v[ids])
                    out = [dict(meta[i], fold=fold, seed=seed, coverage_distance=float(q[0]),
                                average_nearest=float(q[1]), activity_level=float(q[2]))
                           for i, q in zip(ids, measure)]
                    name = note["design"] + "_" + ("contiguous" if reference is not None else mode)
                    rows.extend(trace(out, name, a + delta, b, a, zero, delta))
    raw = pd.DataFrame(rows)
    assert not raw.duplicated(IDS + ["fold", "seed", "arm", "lead"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    joined = raw
    if reference is not None:
        old = pd.read_csv(reference / "physical_leads.csv.gz", low_memory=False)
        joined = pd.concat((old, raw), ignore_index=True)
    assert not joined.duplicated(IDS + ["fold", "seed", "arm", "lead"]).any()
    summarize(pd.concat((joined, baseline(joined)), ignore_index=True), root)
    (root / "scores.json").write_text(json.dumps(dict(
        scorer=digest(Path(__file__)), windows={role: identity(role) for role in VALID}, native_calls=0,
        prior=digest(PRIOR), rows=len(raw),
        previous=digest(reference / "physical_leads.csv.gz") if reference is not None else None,
        weights={f"gap{n['fold']}_{n['design']}_{label}_{s}": w for n, _, label, _, w, s in live},
    ), indent=2) + "\n")
    print("scored", len(raw), "physical lead rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    run(args.output, args.seeds, args.reference)
