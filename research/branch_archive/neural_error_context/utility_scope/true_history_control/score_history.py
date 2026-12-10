"""Score the same-centre contrast, legacy controls and query intervention."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from history_basis import HERE, XOnlyCenter, native_defaults, prepare_pair, source_identity
from kinematics_data import device, digest, physical
from lead_data import fields as legacy_fields
from readout_data import VALID, frozen_state
from score_calibrator import METRICS, REFS
from score_differential import trace
from score_directions import IDS, PRIOR
from score_leads import model


GROUP = ["fold", "design", "role", "domain", "file", "rate", "seed", "arm"]
LABELS = {
    "native": "Native",
    "simple_refit": "SimpleRes",
    "history_anchor": "Frozen X-only state",
    "history_query": "Matched history query",
    "native_query": "Matched DiPred query",
    "legacy_anchor": "Frozen native-informed state",
    "legacy_full": "Legacy full query",
    "legacy_masked": "Legacy masked query",
}
COMPARE = ("native_query", "history_query", "native_replaced", "legacy_full", "legacy_masked",
           "history_anchor", "legacy_anchor", "strong_H", "strong_state_history")
BASELINES = ("native", "simple_refit", "strong_direct", "ordinary_logit", "empirical")


def configurations(root):
    out = {}
    for folder in sorted(root.glob("gap*")):
        note = json.loads((folder / "selection.json").read_text())
        heads = {}
        for weights in folder.glob("*/pipeline.json"):
            state = json.loads(weights.read_text())
            reader, sha = model(weights.parent, "prefix")
            assert state["weight"] == sha
            heads[state["arm"], state["seed"]] = (reader, sha)
        out[note["fold"], note["design"]] = (note, heads)
    assert len(out)
    return out


def take(rows, condition):
    return [i for i, item in enumerate(rows) if (item["domain"] == CYLINDER and item["file"] in condition)
            or item["domain"] == "source"]


def labelled(meta, ids, fold, design, seed):
    return [dict(meta[i], fold=fold, design=design, seed=seed) for i in ids]


@torch.inference_mode()
def history_scores(configs):
    data = []
    center = XOnlyCenter()
    for role in VALID:
        for meta, _, c, y, _, _, scale, (u, v), active, context, full, hist in prepare_pair(role, center):
            for (fold, design), (note, heads) in configs.items():
                ix = take(meta, note["query_files"])
                if not ix:
                    continue
                base, truth = physical(c[ix]), physical(y[ix])
                zero = torch.zeros_like(base)
                for seed in sorted({s for a, s in heads if a != "legacy_masked"}):
                    rows = labelled(meta, ix, fold, design, seed)
                    data.extend(trace(rows, "history_anchor", base, truth, base, zero, zero))
                for (arm, seed), (net, _) in heads.items():
                    if arm == "legacy_masked":
                        continue
                    tests = [(arm, full if arm == "native_query" else hist)]
                    if arm == "native_query":
                        tests.append(("native_replaced", hist))
                    for name, local in tests:
                        z, _ = net(context[ix], local[ix], scale[ix], 0)
                        d = physical(z[..., 0, None] * u[ix] + z[..., 1, None] * v[ix])
                        rank = active[ix].float().mean((1, 2, 3, 4)).tolist()
                        rows = [dict(r, rank2_active=m) for r, m in
                                zip(labelled(meta, ix, fold, design, seed), rank)]
                        data.extend(trace(rows, name, base + d, truth, base, zero, d))
    return data


@torch.inference_mode()
def masked_scores(configs):
    if not any(arm == "legacy_masked" for _, models in configs.values() for arm, _ in models):
        return []
    data = []
    original = frozen_state()
    for role in VALID:
        for meta, c, y, scale, (u, v), (_, pure, _, only) in legacy_fields(role, original):
            for (fold, design), (note, heads) in configs.items():
                ix = take(meta, note["query_files"])
                if not ix:
                    continue
                base, truth = physical(c[ix]), physical(y[ix])
                zero = torch.zeros_like(base)
                for (arm, seed), (net, _) in heads.items():
                    if arm == "legacy_masked":
                        z, _ = net(F.pad(pure[ix], (0, 4)), only[ix], scale[ix], 0)
                        d = physical(z[..., 0, None] * u[ix] + z[..., 1, None] * v[ix])
                        data.extend(trace(labelled(meta, ix, fold, design, seed), arm, base + d,
                                          truth, base, zero, d))
    return data


def benchmarks(raw):
    keep = IDS + ["lead", "fold", "design", "seed"]
    core = raw.loc[raw.arm.eq("history_anchor"), keep]
    measured = pd.read_csv(PRIOR, low_memory=False)
    measured = measured[measured.arm.isin(REFS) & measured.seed.eq(42)].drop(columns="seed")
    out = [core.merge(measured, on=IDS + ["lead"], validate="many_to_many")]
    dir_ = HERE.parent / "coverage_conditioning"
    for path in ("screen", "repeat"):
        old = pd.read_csv(dir_ / path / "physical_leads.csv.gz", low_memory=False)
        original = old[old.arm.eq("frozen_center")].assign(arm="legacy_anchor")
        original = original.assign(design="near")
        full = old[old.arm.isin(("near_zero", "blocked_zero"))].copy()
        full["design"] = full.arm.str.split("_").str[0]
        full["arm"] = "legacy_full"
        old = pd.concat((original, original.assign(design="blocked"), full), ignore_index=True)
        out.append(core.merge(old, on=keep, validate="one_to_many"))
    joined = pd.concat(out, ignore_index=True)
    assert not joined.duplicated(keep + ["arm"]).any()
    return joined


def reports(raw, root):
    fields = ("mse", "dynamic", "mean_field", "lag1", "lag4", "energy", "dot",
              "fluctuation", "fluct_corr", "rank2_active")
    summary = raw.groupby(GROUP)[list(fields)].mean()
    for key, lead in (("first", raw.lead.eq(1)), ("early5", raw.lead.le(5)), ("late5", raw.lead.ge(16))):
        summary[key] = raw[lead].groupby(GROUP).mse.mean()
    files = summary.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    numeric = raw[raw.domain.eq(CYLINDER)]
    common = (numeric.rate.eq(1) & numeric.lead.mod(2).eq(0)) | (numeric.rate.eq(2) & numeric.lead.le(10))
    comparisons = []
    cases = [("full", files, METRICS),
             ("common", numeric[common].groupby(GROUP).mse.mean().reset_index(), ("mse",)),
             ("other", numeric[~common].groupby(GROUP).mse.mean().reset_index(), ("mse",))]
    for segment, data, metrics in cases:
        for setup, values in data.groupby("design"):
            cyl = values[values.domain.eq(CYLINDER)]
            groups = [*list(values.groupby("domain")), *((f"rate{r}", v) for r, v in cyl.groupby("rate")),
                      *((f"gap{f}", v) for f, v in cyl.groupby("fold"))]
            for cohort, subset in groups:
                active = set(subset.arm)
                for arm in COMPARE[:5]:
                    if arm not in active:
                        continue
                    for ref in COMPARE + BASELINES:
                        if ref == arm or ref not in active:
                            continue
                        for target in metrics:
                            value = paired(subset, target, "arm", arm, ref)
                            if value:
                                comparisons.append(dict(segment=segment, design=setup, cohort=cohort,
                                                        arm=arm, reference=ref, metric=target, **value))
    pd.DataFrame(comparisons).to_csv(root / "comparisons.csv", index=False)
    levels = ["design", "role", "domain", "rate", "seed", "arm", "lead"]
    curves = raw.groupby(GROUP + ["lead"]).mse.mean().groupby(level=levels).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    focus = curves[curves.domain.isin((CYLINDER, "source"))]
    for (design, region, rate), group in focus.groupby(["design", "domain", "rate"]):
        data = group[group.arm.isin(LABELS)].groupby(["lead", "arm"]).mse.mean().unstack("arm")
        render(data, {k: v for k, v in LABELS.items() if k in data}, root / f"{design}_{region}_rate{rate}")


def run(root):
    device()
    native_defaults()
    fitted = configurations(root)
    own = pd.DataFrame(history_scores(fitted) + masked_scores(fitted))
    key = IDS + ["fold", "design", "seed", "arm", "lead"]
    assert not own.duplicated(key).any()
    own.to_csv(root / "physical_leads.csv.gz", index=False)
    prior = benchmarks(own)
    joined = pd.concat((own, prior), ignore_index=True)
    assert not joined.duplicated(key).any()
    reports(joined, root)
    base = HERE.parent / "coverage_conditioning"
    (root / "scores.json").write_text(json.dumps(dict(
        scorer=digest(Path(__file__)), new_native_evaluations=0, rows=len(own), prior=digest(PRIOR),
        history_inputs={r: source_identity(r) for r in VALID},
        prior_full={d: digest(base / d / "physical_leads.csv.gz") for d in ("screen", "repeat")},
        weights={f"gap{f}_{des}_{arm}_{seed}": sha for (f, des), (_, readers) in fitted.items()
                 for (arm, seed), (_, sha) in readers.items()},
    ), indent=2) + "\n")
    print("Scored", len(own), "physical lead rows.", flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--output", type=Path, default=HERE / "screen")
    run(pa.parse_args().output)
