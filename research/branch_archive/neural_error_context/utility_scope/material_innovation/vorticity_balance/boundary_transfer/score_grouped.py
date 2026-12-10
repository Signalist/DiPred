"""Score grouped holdouts under identical physical clocks and matched anchors."""
import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_grouped import ARMS, FOLDS, OUT as FIT, ROOT, STEPS
from run_innovations import read_json
from score_coverage import compare
from score_external import METRICS

OUT = ROOT / "grouped_score"
MATCHED = ("native", "simple_refit", "strong_direct", "frozen_history", "motion_point", "ordinary_logit",
           "ordinary_ridge", "empirical", "persistence", "past_mean", "released_full_band", "linear", "fforma6")
PAIRS = [(a, b) for a in ARMS for b in MATCHED]
PAIRS += [("local_native", "local_history"), ("global_native", "global_history"),
          ("local_native", "global_native"), ("local_history", "global_history")]
CHART = {"native": "Native DiPred", "simple_refit": "SimpleRes", "frozen_history": "Frozen history",
         "ordinary_ridge": "Ordinary ridge", "motion_point": "Frozen motion",
         "local_native": "Local-scale Native query", "local_history": "Local-scale strict history"}


def grouped_bounds(rows, metric, arm, ref):
    paired = rows[rows.label.isin((arm, ref))].pivot(index=["file", "group", "clock"], columns="label", values=metric)
    p = paired[[arm, ref]].unstack("clock")
    assert p.notna().all().all()
    a = p.to_numpy().reshape(len(p), 2, 2).transpose(0, 2, 1)
    g = p.index.get_level_values("group").to_numpy()
    members = np.stack([(g == kind) for kind in np.unique(g)])
    totals = np.einsum("gf,frc->grc", members, a)
    ids = np.random.default_rng(295).integers(0, len(totals), size=(2400, len(totals)))
    sample = totals[ids].sum(axis=1)
    by_rate = 100 * (1 - sample[..., 0] / sample[..., 1])
    values = np.column_stack((by_rate.mean(1), by_rate))
    bounds = np.quantile(values, (.025, .975), axis=0)
    return bounds, len(totals)


def verify(raw):
    q = raw[raw.arm.isin(ARMS)]
    real = q[q.role.eq("measured")]
    assert real.groupby(["file", "arm", "checkpoint", "rate", "boundary", "lead"]).fold.nunique().eq(1).all()
    actual = {i: tuple(sorted(set(g.group.astype(str)))) for i, g in real.groupby("fold")}
    assert actual == dict(enumerate(FOLDS))
    numeric = q[~q.role.eq("measured")]
    assert numeric.groupby(["file", "arm", "checkpoint", "rate", "boundary", "lead"]).fold.nunique().eq(len(FOLDS)).all()


def table(raw, step):
    selected = raw[raw.checkpoint.isin((0, step))]
    keys = ["domain", "file", "group", "role", "boundary", "rate", "lead", "arm"]
    return selected.groupby(keys, as_index=False)[list(METRICS)].mean().rename(columns={"arm": "label"})


def main():
    OUT.mkdir(exist_ok=True)
    fit = FIT / "receipt.json"
    data = FIT / "physical_leads.csv.gz"
    assert sha_file(data) == read_json(fit)["products"][data.name]
    raw = pd.read_csv(data)
    verify(raw)
    rows = []
    series = []
    for step in STEPS:
        q = table(raw, step)
        common = q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) | (q.rate.eq(2) & q.lead.le(10))]
        for view, frame, metrics in (("full", q, METRICS), ("common", common, ("mse",))):
            for role, values in frame.groupby("role"):
                keys = ["domain", "file", "group", "clock", "label"]
                f = values.assign(clock=values.rate).groupby(keys, as_index=False)[list(metrics)].mean()
                names = set(f.label)
                for a, b in PAIRS:
                    if not {a, b}.issubset(names):
                        continue
                    for m in metrics:
                        bounds, groups = grouped_bounds(f, m, a, b)
                        for row in compare(f, m, a, b):
                            if row["domain"] == "macro":
                                continue
                            r = row["rate"]
                            rows.append(dict(role=role, view=view, step=step, metric=m, arm=a, reference=b,
                                             groups=groups, group_lo=bounds[0, r], group_hi=bounds[1, r], **row))
        if step == STEPS[-1]:
            for (role, rate), group in q[q.label.isin(CHART)].groupby(["role", "rate"]):
                by_file = group.groupby(["file", "label", "lead"]).mse.mean()
                curve = by_file.groupby(level=["label", "lead"]).mean().unstack("label")
                assert curve.index.tolist() == list(range(1, 21)) and set(curve) == set(CHART)
                render(curve, CHART, OUT / f"{role}_rate{rate}")
                series.append(curve.reset_index().assign(role=role, rate=rate))
    counts = raw.groupby(["role", "arm", "checkpoint", "fold"]).size().reset_index(name="lead_rows")
    counts.to_csv(OUT / "sample_counts.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "paired.csv", index=False)
    pd.concat(series, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    charts = list(OUT.glob("*.png"))
    assert len(charts) == 12 and all(Image.open(p).size == (1500, 600) for p in charts)
    write(OUT / "receipt.json", dict(fit=sha_file(fit), code=sha_file(__file__), rows=len(summary),
          new_native_denoises=0, products={p.name: sha_file(p) for p in OUT.iterdir() if p.name != "receipt.json"}))
    mask = "step==640 & rate==0 & metric=='mse' & view=='full'"
    print(summary.query(mask).query("reference in ['frozen_history','ordinary_ridge','motion_point','local_history','global_history']")
          [["role", "arm", "reference", "effect_pct", "group_lo", "group_hi", "candidate_mse", "reference_mse"]]
          .round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
