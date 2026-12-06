"""Evaluate the learned third-axis correction against matched full-window controls."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from history_basis import HERE, XOnlyCenter, native_defaults
from kinematics_data import device, digest, physical
from learn_action import ARMS, ActionHead, fields, identity
from readout_data import VALID
from score_calibrator import METRICS, REFS
from score_differential import trace
from score_directions import IDS, PRIOR


GROUP = ["scope", "role", "domain", "file", "rate", "seed", "arm"]
LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", strong_H="Strong H",
              ordinary_logit="Ordinary learned combination", centre="Frozen X-only centre",
              history3="History geometry and query", history3_query="History geometry and native query",
              native3="Native geometry and query")


def load_head(folder, arm):
    path = folder / f"{arm}.pt"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["weight"] == digest(path)
    saved = torch.load(path, map_location="cpu")
    net = ActionHead(*saved["dims"]).cuda().eval()
    net.load_state_dict(saved["state"])
    assert sum(p.numel() for p in net.parameters()) == saved["params"]
    return net, meta


def increment(net, context, local, scale, axes):
    coef, _ = net(context, local, scale, 0)
    return physical(sum(coef[..., j, None] * axis for j, axis in enumerate(axes)))


@torch.inference_mode()
def evaluate(models):
    centre = XOnlyCenter()
    highest = json.loads((HERE / "screen/gap3_near/selection.json").read_text())["query_files"]
    data = []
    for role in VALID:
        for rows, c, y, scale, context, features in fields(role, centre):
            base, truth = physical(c), physical(y)
            for (scope, seed), heads in models.items():
                ix = list(range(len(rows))) if scope == "all" else [
                    j for j, r in enumerate(rows) if r["domain"] == "source" or r["file"] in highest]
                if not ix:
                    continue
                selected = [dict(rows[j], scope=scope, seed=seed) for j in ix]
                anchor, target = base[ix], truth[ix]
                zero = torch.zeros_like(anchor)
                data.extend(trace(selected, "centre", anchor, target, anchor, zero, zero))
                for arm, (net, _) in heads.items():
                    basis, local = features[arm]
                    axes = tuple(v[ix] for v in basis)
                    d = increment(net, context[ix], local[ix], scale[ix], axes)
                    rows_with_rank = [dict(r, third_active=a) for r, a in zip(selected,
                                      axes[-1].square().mean(-1).gt(0).float().mean((1, 2, 3)).tolist())]
                    data.extend(trace(rows_with_rank, arm, anchor + d, target, anchor, zero, d))
    return pd.DataFrame(data)


def baselines(scores):
    key = IDS + ["lead"]
    index = scores.loc[scores.arm.eq("centre"), key + ["scope", "seed"]]
    prior = pd.read_csv(PRIOR, low_memory=False)
    prior = prior[prior.arm.isin(REFS) & prior.seed.eq(42)].drop(columns="seed")
    usual = index.merge(prior, on=key, validate="many_to_many")
    prev = pd.read_csv(HERE / "screen/physical_leads.csv.gz", low_memory=False)
    keep = (prev["fold"].eq(3) & prev.arm.isin(("native_query", "history_query")))
    candidates = prev.loc[keep].assign(scope=lambda d: "high_" + d.design)
    candidates = candidates.drop(columns=["design", "seed", "fold"])
    high = index.merge(candidates, on=key + ["scope"], validate="many_to_many")
    return pd.concat((scores, usual, high), ignore_index=True)


def reports(scores, root):
    metrics = [k for k in ("mse", "dynamic", "mean_field", "lag1", "lag4", "energy", "dot",
                          "fluctuation", "fluct_corr", "third_active") if k in scores]
    summary = scores.groupby(GROUP)[metrics].mean()
    for key, selected in (("first", scores.lead.eq(1)), ("early5", scores.lead.le(5)),
                          ("late5", scores.lead.ge(16))):
        summary[key] = scores[selected].groupby(GROUP).mse.mean()
    files = summary.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    out = []
    tests = list(METRICS) + ["fluctuation"]
    for (scope, seed), data in files.groupby(["scope", "seed"]):
        cyl = data[data.domain.eq(CYLINDER)]
        cohorts = [("all_domains", data), *data.groupby("domain"),
                   *((f"cylinder_rate{r}", x) for r, x in cyl.groupby("rate"))]
        for cohort, subset in cohorts:
            names = set(subset.arm)
            for arm in (a for a in ARMS if a in names):
                for ref in sorted(names - {arm}):
                    for metric in tests:
                        if value := paired(subset, metric, "arm", arm, ref):
                            out.append(dict(scope=scope, seed=seed, cohort=cohort, arm=arm,
                                            reference=ref, metric=metric, **value))
    pd.DataFrame(out).to_csv(root / "comparisons.csv", index=False)
    curves = scores.groupby(GROUP + ["lead"]).mse.mean().groupby(
        level=["scope", "domain", "rate", "seed", "arm", "lead"]).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    for (scope, region, rate), group in curves.groupby(["scope", "domain", "rate"]):
        if region in ("source", CYLINDER):
            data = group[group.arm.isin(LABELS)].groupby(["lead", "arm"]).mse.mean().unstack("arm")
            render(data, {k: label for k, label in LABELS.items() if k in data},
                   root / f"{scope}_{region}_rate{rate}")


def run(root):
    device()
    native_defaults()
    models = {}
    for folder in sorted(root.glob("*_*")):
        if not folder.is_dir():
            continue
        scope, seed = folder.name.rsplit("_", 1)
        heads = {a: load_head(folder, a) for a in ARMS if (folder / f"{a}.json").is_file()}
        if heads:
            models[scope, int(seed)] = heads
    assert models
    own = evaluate(models)
    key = IDS + ["scope", "seed", "arm", "lead"]
    assert not own.duplicated(key).any()
    own.to_csv(root / "physical_leads.csv.gz", index=False)
    scores = baselines(own)
    assert not scores.duplicated(key).any()
    reports(scores, root)
    prior = HERE / "screen/physical_leads.csv.gz"
    (root / "scores.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), native_calls=0, rows=len(own), source={r: identity(r) for r in VALID},
        prior=digest(PRIOR), two_axis_scores=digest(prior),
        weights={f"{s}_{n}_{a}": meta["weight"] for (s, n), heads in models.items()
                 for a, (_, meta) in heads.items()},
    ), indent=2) + "\n")
    print("Scored", len(own), "physical lead rows.", flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--output", type=Path, default=HERE / "learned_action")
    run(pa.parse_args().output)
