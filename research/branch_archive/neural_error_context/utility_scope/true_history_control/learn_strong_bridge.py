"""Fit equal-capacity signed actions around the same ordinary learned predictor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from direction_data import by_ref, prepare, subsets, tiles
from history_basis import HERE, XOnlyCenter, geometry, native_defaults, prepare_pair, source_identity
from kinematics_data import device, digest, physical
from learn_action import fit, third_axis, tokens
from readout_data import FIT, VALID
from score_action import increment, load_head
from score_calibrator import METRICS
from score_differential import trace
from score_directions import IDS, PRIOR


ARMS = ("history3_query", "native3")
ROOT = HERE / "strong_base_learning"
LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", ordinary_logit="Frozen learned combination",
              history3_query="History direction", native3="DiPred direction")


@torch.inference_mode()
def features(role, history):
    raw = prepare(role)
    ids = subsets(raw, role)
    start = 0
    for rows, x, _, y, h, lib, scale, _, _, context, _, _ in prepare_pair(role, history):
        batch = ids[start:start + len(rows)]
        refs = by_ref(raw["refs"][batch])
        assert [raw["meta"][j] for j in batch] == rows
        centre = tiles(refs["ordinary_logit"].cuda())
        q = refs["native"].cuda()
        u, v, active = geometry(centre, h, lib)
        heads = {}
        for arm in ARMS:
            w, _ = third_axis(centre, h, lib, (u, v), q if arm == "native3" else None)
            axes = (u, v, w * active)
            heads[arm] = (axes, tokens(x, centre, h, lib, axes, scale, q))
        yield rows, centre, y, scale, context, heads
        start += len(rows)
    assert start == len(ids)


def identity(role):
    return dict(code=digest(Path(__file__)), ancestor=source_identity(role), native_calls=0)


def packed(data):
    # Fit stores the quadratic form of the complete physical forecast error.
    store, rows = {}, []
    for marks, base, truth, scale, ctx, heads in data:
        rows.extend(marks)
        residual = truth - base
        batch = dict(context=ctx, scale=scale, risk=residual.square().mean((2, 3, 4)))
        for arm, (axes, local) in heads.items():
            g = torch.stack(axes, -1)
            batch[arm + "_local"] = local
            batch[arm + "_gram"] = g.transpose(-1, -2) @ g / g.shape[-2]
            batch[arm + "_target"] = (g * residual[..., None]).mean(-2)
        for k, v in batch.items():
            assert v.isfinite().all()
            store.setdefault(k, []).append(v)
    a = {k: torch.cat(v) for k, v in store.items()}
    return a, pd.DataFrame(rows).assign(prior=a["risk"].mean(1).cpu().numpy())


def load_data(roles, centre):
    a, m = packed(x for r in roles for x in features(r, centre))
    return a, m, {r: identity(r) for r in roles}


@torch.inference_mode()
def score(centre, models):
    records = []
    for role in VALID:
        for rows, c, y, scale, ctx, all_heads in features(role, centre):
            anchor, target = physical(c), physical(y)
            empty = torch.zeros_like(anchor)
            records.extend(trace(rows, "ordinary_logit", anchor, target, anchor, empty, empty))
            for arm, (net, _) in models.items():
                axes, local = all_heads[arm]
                d = increment(net, ctx, local, scale, axes)
                records.extend(trace(rows, arm, anchor + d, target, anchor, empty, d))
    return pd.DataFrame(records)


def report(raw):
    root = ROOT
    assert not raw.duplicated(IDS + ["arm", "lead"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    index = raw[raw.arm.eq("ordinary_logit")][IDS + ["lead"]]
    prior = pd.read_csv(PRIOR, low_memory=False)
    refs = ("native", "simple_refit", "strong_direct", "strong_H", "ordinary_ridge", "empirical")
    old = prior[prior.arm.isin(refs) & prior.seed.eq(42)]
    data = pd.concat((raw, index.merge(old, on=IDS + ["lead"], validate="one_to_many")))
    assert not data.duplicated(IDS + ["arm", "lead"]).any()
    keys = ["role", "domain", "file", "rate", "arm"]
    score = data.groupby(keys)[list(METRICS[:5]) + ["fluctuation", "fluct_corr"]].mean()
    for name, selected in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16))):
        score[name] = data[selected].groupby(keys).mse.mean()
    score = score.reset_index()
    score.to_csv(root / "files.csv", index=False)
    values = []
    cyl = score[score.domain.eq("numerical_cylinder")]
    cohorts = [("all_domains", score), *score.groupby("domain"),
               *((f"cylinder_rate{r}", x) for r, x in cyl.groupby("rate"))]
    for group, subset in cohorts:
        for arm in ARMS:
            for ref in sorted(set(subset.arm) - {arm}):
                for k in METRICS:
                    if result := paired(subset, k, "arm", arm, ref):
                        values.append(dict(cohort=group, arm=arm, reference=ref, metric=k, **result))
    pd.DataFrame(values).to_csv(root / "paired.csv", index=False)
    curve = data.groupby(keys + ["lead"]).mse.mean().groupby(level=["domain", "rate", "arm", "lead"]).mean()
    curve = curve.reset_index()
    curve.to_csv(root / "curves.csv", index=False)
    for (domain, rate), group in curve.groupby(["domain", "rate"]):
        if domain in ("source", "numerical_cylinder"):
            t = group.pivot(index="lead", columns="arm", values="mse")
            render(t, LABELS, root / f"{domain}_rate{rate}")


def main():
    device()
    native_defaults()
    centre = XOnlyCenter()
    train, valid = load_data(FIT, centre), load_data(VALID, centre)
    tx, vx = (np.arange(len(pack[1])) for pack in (train, valid))
    assert len(tx) == 2199 and len(vx) == 372
    for arm in ARMS:
        fit(ROOT / "all_42", (tx, vx), train, valid, arm, 42, 900)
    models = {name: load_head(ROOT / "all_42", name) for name in ARMS}
    raw = score(centre, models)
    report(raw)
    (ROOT / "scores.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), fit=train[2], validation=valid[2], rows=len(raw),
        native_calls=0, weights={a: rec["weight"] for a, (_, rec) in models.items()}),
        indent=2) + "\n")
    print(len(raw), "strong-centre neural physical lead rows", flush=True)


if __name__ == "__main__":
    main()
