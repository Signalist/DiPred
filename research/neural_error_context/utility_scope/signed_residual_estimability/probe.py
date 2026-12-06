"""Use matched regularized probes to predict the signed native coefficient."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER, designs
from estimability_data import CENTRES, HERE, MODES, Support, role_identity, samples
from history_basis import native_defaults
from kinematics_data import device, digest, physical
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR
from direction_data import tiles

RIDGE = .035
CAP = 1.
KEYS = ["scope", "centre", "role", "domain", "file", "rate", "arm"]


def moments(x, z, power, weight):
    data = torch.cat((x, torch.ones_like(x[..., :1]), z[..., None]), -1).flatten(1, -2)
    full = torch.cat((power, weight), -1)
    lhs = data[..., :-1]
    rhs = torch.cat((lhs * full[..., :1], data[..., -1:] * full[..., 1:]), -1)
    return (lhs.transpose(-1, -2) @ rhs).double()


def fitted(gram):
    a, b = gram[:, :-1], gram[:, -1]
    n = a[-1, -1].clamp_min(1e-12)
    mean = a[:-1, -1] / n
    sd = (a.diag()[:-1] / n - mean.square()).clamp_min(3e-6).sqrt()
    w = torch.diag(torch.cat((sd.reciprocal(), sd.new_ones(1))))
    w[:-1, -1] = -mean / sd
    regularization = torch.eye(len(a), dtype=a.dtype, device=a.device) * (RIDGE * n)
    regularization[-1, -1] = 0
    return (w.T @ torch.linalg.solve(w @ a @ w.T + regularization, w @ b)).float()


def stored_roles():
    from direction_data import prepare, subsets
    return {r: [p["meta"][i] for i in subsets(p, r)] for r in FIT + VALID for p in (prepare(r),)}


def config(train, valid):
    all_fit = np.arange(len(train))
    all_query = np.arange(len(valid))
    result = {"all": (all_fit, all_query)}
    for (fold, label), (a, _, note) in designs(train, valid).items():
        if label == "blocked":
            q = np.flatnonzero(valid.domain.eq(CYLINDER) & valid.file.isin(note["query_files"]))
            result[f"blocked{fold}"] = (a, q)
    return result


def row_hash(frame, ix):
    s = frame.iloc[ix][IDS].to_csv(index=False).encode()
    return hashlib.sha256(s).hexdigest()


def fit(support, train, selections):
    counts = train.groupby(["domain", "file"]).file.transform("size")
    domains = train.groupby("domain").file.transform("nunique")
    file_w = torch.as_tensor((1 / (counts * domains)).to_numpy(), device="cuda", dtype=torch.float32)
    blocks = {}
    pos = 0
    for role in FIT:
        for rows, truth, scale, packs in samples(role, support):
            n = len(rows)
            w = file_w[pos:pos+n] / scale.square().mean((1, 2)).clamp_min(1e-12)
            w = w[:, None, None, None, None] * scale[:, None, ..., None].square()
            for centre, (base, direction, features) in packs.items():
                residual = tiles(truth) - base
                target = (residual * direction).mean(-1) / scale[:, None]
                energy = direction.square().mean(-1)
                weight = w.expand(*target.shape, 1).flatten(1, -2)
                power = energy.flatten(1)[..., None] * weight
                for arm, x in features.items():
                    blocks.setdefault((centre, arm), []).append(moments(x, target, power, weight))
            pos += n
        print("fit feature moments", role, pos, flush=True)
    assert pos == len(train)
    solved = {}
    for (centre, arm), seq in blocks.items():
        bank = torch.cat(seq)
        solved[centre, arm] = {scope: fitted(bank[indices].sum(0)) for scope, (indices, _) in selections.items()}
    return solved


def forecast(marks, arm, base, truth, direction, alpha, target, scale):
    delta = physical(alpha[..., None] * direction)
    pred = base + delta
    rows = physical_rows(marks, arm, pred, truth, base)
    live = direction.square().mean(-1) > 0
    measurable = live & (target.abs() > .05)
    hits = measurable & (alpha * target > 0)
    sign_pred = alpha.sign() * .3 * scale[:, None]
    eq_energy = physical(sign_pred[..., None] * direction)
    stats = torch.stack((measurable.sum((2, 3)), hits.sum((2, 3)),
                         ((base + eq_energy - truth).square().mean((1, 3, 4))),
                         (alpha / scale[:, None]).abs().ge(CAP - 1e-6).sum((2, 3))), -1)
    return [dict(r, sign_total=t, sign_hits=h, fixed_amplitude_mse=f, at_bound=b)
            for r, (t, h, f, b) in zip(rows, stats.flatten(0, 1).tolist())]


def predict(support, selections, params, validation):
    blocks = {scope: set(q) for scope, (_, q) in selections.items()}
    result = []
    pos = 0
    for role in VALID:
        for rows, y, scale, features in samples(role, support):
            for scope, chosen in blocks.items():
                k = [j for j in range(len(rows)) if pos + j in chosen]
                if not k:
                    continue
                t, s = y[k], scale[k]
                lim = s[:, None]
                for label, (c, axis, local) in features.items():
                    b, d = physical(c[k]), axis[k]
                    target = ((tiles(t) - c[k]) * d).mean(-1) / lim
                    rank = d.square().mean(-1)
                    opts = {arm: ((local[arm][k] @ params[label, arm][scope][:-1] +
                                   params[label, arm][scope][-1]).clamp(-CAP, CAP) * lim)
                            for arm in MODES}
                    opts["bound_oracle"] = (target / rank.clamp_min(1e-12)).clamp(-CAP, CAP) * lim
                    opts["centre"] = torch.zeros_like(target)
                    tag = "blocked" if scope.startswith("blocked") else scope
                    marks = [dict(rows[j], centre=label, scope=tag, fold=scope) for j in k]
                    for arm, output in opts.items():
                        result.extend(forecast(marks, arm, b, t, d, output, target, s))
            pos += len(rows)
        print("scored physical windows through", role, pos, flush=True)
    assert pos == len(validation)
    return pd.DataFrame(result)


def report(raw):
    root = HERE / "screen"
    assert not raw.duplicated(IDS + ["scope", "centre", "arm", "lead"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    prior = pd.read_csv(PRIOR, low_memory=False)
    refs = prior[prior.arm.isin(REFS) & prior.seed.eq(42)]
    shared = raw[raw.arm.eq("centre")][IDS + ["scope", "centre", "lead"]]
    anchor = raw[raw.arm.eq("centre") & raw.scope.eq("all")]
    checkpoint = anchor.merge(refs, left_on=IDS + ["centre", "lead"], right_on=IDS + ["arm", "lead"],
                              validate="one_to_one")
    assert len(checkpoint) == len(anchor)
    assert np.allclose(checkpoint.mse_x, checkpoint.mse_y, atol=2e-8, rtol=3e-5)
    all_output = pd.concat([raw, shared.merge(refs, on=IDS + ["lead"], validate="many_to_many")])
    details = ["energy", "dot", "sign_total", "sign_hits", "fixed_amplitude_mse", "fluctuation", "fluct_corr"]
    grouped = all_output.groupby(KEYS)[list(METRICS[:5]) + details].mean()
    for name, good in (("first", all_output.lead.eq(1)), ("early5", all_output.lead.le(5)),
                       ("late5", all_output.lead.ge(16))):
        grouped[name] = all_output[good].groupby(KEYS).mse.mean()
    files = grouped.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    metrics = (*METRICS, "fixed_amplitude_mse")
    pieces = []
    for (scope, centre), block in files.groupby(["scope", "centre"]):
        cyl = block[block.domain.eq(CYLINDER)]
        groups = [("all_domains", block), *block.groupby("domain"),
                  *((f"cylinder_rate{r}", part) for r, part in cyl.groupby("rate"))]
        for cohort, g in groups:
            for a in (*MODES, "bound_oracle"):
                for b in ("centre", *MODES, "native", "simple_refit", "strong_direct", "ordinary_logit", "strong_H",
                          "empirical"):
                    if a == b or not {a, b}.issubset(g.arm):
                        continue
                    for m in metrics:
                        use = g[g.arm.isin((a, b))]
                        if v := paired(use, m, "arm", a, b):
                            pieces.append(dict(scope=scope, centre=centre, cohort=cohort, arm=a,
                                               reference=b, metric=m, **v))
    pd.DataFrame(pieces).to_csv(root / "paired.csv", index=False)
    diag = files[files.arm.isin(MODES)].groupby(["scope", "centre", "domain", "rate", "arm"])[
        ["mse", "energy", "dot", "sign_total", "sign_hits", "fixed_amplitude_mse"]].mean()
    diag["sign_accuracy"] = diag.sign_hits / diag.sign_total
    diag.to_csv(root / "projection_diagnostics.csv")
    curve = all_output.groupby(KEYS + ["lead"]).mse.mean().groupby(
        level=["scope", "centre", "domain", "rate", "arm", "lead"]).mean().reset_index()
    curve.to_csv(root / "curves.csv", index=False)
    labels = dict(native="Native DiPred", centre="Frozen centre", motion="History motion",
                  magnitude="Observed magnitudes", displaced="Displaced hindcast errors", signed="Signed hindcast errors")
    for (scope, centre, domain, rate), group in curve.groupby(["scope", "centre", "domain", "rate"]):
        if domain in ("source", CYLINDER):
            pivot = group[group.arm.isin(labels)].pivot(index="lead", columns="arm", values="mse")
            render(pivot, labels, root / f"{scope}_{centre}_{domain}_r{rate}")


def main():
    device()
    native_defaults()
    support = Support()
    source = stored_roles()
    train = pd.DataFrame([row for role in FIT for row in source[role]])
    valid = pd.DataFrame([row for role in VALID for row in source[role]])
    assert len(train) == 2199 and len(valid) == 372
    assert set(zip(train.domain, train.file)).isdisjoint(zip(valid.domain, valid.file))
    choices = config(train, valid)
    coeff = fit(support, train, choices)
    root = HERE / "screen"
    root.mkdir(exist_ok=True)
    checkpoint = root / "weights.pt"
    torch.save({f"{c}/{a}": {s: w.cpu() for s, w in v.items()} for (c, a), v in coeff.items()}, checkpoint)
    raw = predict(support, choices, coeff, valid)
    report(raw)
    (root / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), weights=digest(checkpoint), rows=len(raw), ridge=RIDGE, cap=CAP,
        roles={r: role_identity(r) for r in FIT + VALID}, prior=digest(PRIOR), offsets=[8, 12, 16],
        splits={key: dict(fit=len(a), query=len(b), fit_sha=row_hash(train, a), query_sha=row_hash(valid, b))
                for key, (a, b) in choices.items()}, extra_native_denoises=0,
    ), indent=2) + "\n")
    print("Verified full fixed centres and scored", len(raw), "physical lead rows.", flush=True)


if __name__ == "__main__":
    main()
