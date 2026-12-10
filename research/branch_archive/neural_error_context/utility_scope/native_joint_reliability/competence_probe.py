"""Check whether denoiser cues estimate the relative competence of fixed forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from direction_data import prepare, subsets
from history_basis import XOnlyCenter, native_defaults
from joint_data import CENTRES, HERE, MODES, identity, windows
from kinematics_data import device, digest, physical
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS, PRIOR


ROOT = HERE / "competence"
RIDGE = .03
LABELS = dict(native="Native", strong_state_history="History", ordinary_logit="Ordinary combination",
              final="Final point cues", frame="Stage cues per frame", joint="Joint stage cues",
              mismatched="Mismatched stage cues")


def prepared(history, roles):
    for role in roles:
        for rows, y, scale, both in windows(role, history):
            one, two = (both[c] for c in CENTRES)
            H, context, local, cue, _ = one
            C = two[0]
            direction = C - H
            rms = (direction.square().mean(-1).sqrt() / scale[:, None]).asinh()[..., None]
            obs = context[..., :19][:, None].expand(*rms.shape[:-1], 19)
            # The ordinary forecast itself is present in all four information sets.
            common = torch.cat((local, obs, rms, torch.ones_like(rms)), -1)
            view = {k: torch.cat((x, common), -1) for k, x in cue.items()}
            yield rows, y, H, direction, view


def file_weights(roles):
    all_meta = []
    for role in roles:
        p = prepare(role)
        all_meta.extend([p["meta"][i] for i in subsets(p, role)])
    f = pd.DataFrame(all_meta)
    n = f.groupby(["domain", "file"]).file.transform("size")
    strata = f.groupby("domain").file.transform("nunique")
    return {(d, f): w for d, f, w in zip(f.domain, f.file, (1 / (n * strata)).to_numpy())}


def solution(G, y):
    N = G[-1, -1].clamp_min(1e-24)
    mean = G[:-1, -1] / N
    norm = (G.diag()[:-1] / N - mean.square()).clamp_min(1e-6).sqrt()
    S = torch.diag(torch.cat((norm.reciprocal(), norm.new_ones(1))))
    S[:-1, -1] = -mean / norm
    penalty = torch.eye(len(G), dtype=G.dtype, device=G.device) * (RIDGE * N)
    penalty[-1, -1] = 0
    return (S.T @ torch.linalg.solve(S @ G @ S.T + penalty, S @ y)).float()


@torch.inference_mode()
def train(history):
    weight = file_weights(FIT)
    terms = {}
    n = 0
    for rows, y, base, d, view in prepared(history, FIT):
        yn = ((y - base) * d).mean(-1)
        dn = d.square().mean(-1)
        w = torch.tensor([weight[r["domain"], r["file"]] for r in rows], device="cuda", dtype=d.dtype)
        nw = w[:, None, None, None, None]
        dx = (dn[..., None] * nw).flatten(0, -2)
        dy = (yn[..., None] * nw).flatten(0, -2)
        for key, x in view.items():
            F = x.flatten(0, -2)
            A, b = (F.T @ (F * dx)).double(), (F.T @ dy).double().squeeze(-1)
            if key in terms:
                a, e = terms[key]
                A, b = A + a, b + e
            terms[key] = (A, b)
        n += len(rows)
    assert n == 2199
    coeffs = {a: solution(*t) for a, t in terms.items()}
    xx, yy = terms["final"]
    intercept = (yy[-1] / xx[-1, -1].clamp_min(1e-12)).clamp(0, 1).float()
    return coeffs, intercept


@torch.inference_mode()
def predictive_rows(history, models, intercept):
    result = []
    for rows, y, H, d, view in prepared(history, VALID):
        base, seen = physical(H), physical(y)
        dot = ((y - H) * d).mean(-1)
        power = d.square().mean(-1)
        actions = {k: (v @ models[k]).clamp(0, 1) for k, v in view.items()}
        actions.update(strong_state_history=torch.zeros_like(power), ordinary_logit=torch.ones_like(power),
                       constant=torch.ones_like(power) * intercept, oracle=(dot / power.clamp_min(1e-12)).clamp(0, 1))
        for arm, z in actions.items():
            pred = base + physical(z[..., None] * d)
            rec = physical_rows(rows, arm, pred, seen, base)
            coef = z.mean((2, 3)).flatten().tolist()
            result.extend(dict(r, ordinary_fraction=a) for r, a in zip(rec, coef))
    return pd.DataFrame(result)


def reports(data):
    data.to_csv(ROOT / "physical_leads.csv.gz", index=False)
    keys = ["role", "domain", "file", "rate", "arm"]
    g = data.groupby(keys)
    f = g[list(METRICS[:5]) + ["ordinary_fraction", "energy", "dot"]].mean()
    for name, good in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16))):
        f[name] = data[good].groupby(keys).mse.mean()
    f = f.reset_index()
    f.to_csv(ROOT / "files.csv.gz", index=False)
    stats = []
    for label, rows in [("all_domains", f), *f.groupby("domain")]:
        for a in (*MODES, "oracle"):
            for b in ("strong_state_history", "ordinary_logit", "constant", *MODES):
                if a == b:
                    continue
                for metric in (METRICS if a == "joint" else ("mse",)):
                    if v := paired(rows[rows.arm.isin((a,b))], metric, "arm", a, b):
                        stats.append(dict(cohort=label, arm=a, reference=b, metric=metric, **v))
    pd.DataFrame(stats).to_csv(ROOT / "paired.csv", index=False)
    prior = pd.read_csv(PRIOR, low_memory=False)
    native = prior[prior.seed.eq(42) & prior.arm.eq("native")]
    raw = pd.concat((data, data[data.arm.eq("strong_state_history")][IDS + ["lead"]]
                     .merge(native, on=IDS + ["lead"], validate="one_to_one")))
    curve = raw.groupby(keys + ["lead"]).mse.mean().groupby(
        level=["domain", "rate", "arm", "lead"]).mean().reset_index()
    curve.to_csv(ROOT / "curves.csv", index=False)
    for (domain, rate), part in curve.groupby(["domain", "rate"]):
        if domain in ("source", "numerical_cylinder"):
            table = part[part.arm.isin(LABELS)].pivot(index="lead", columns="arm", values="mse")
            render(table, LABELS, ROOT / f"{domain}_r{rate}")


def main():
    device()
    native_defaults()
    H = XOnlyCenter()
    model, initial = train(H)
    ROOT.mkdir(exist_ok=True)
    weight = ROOT / "weights.pt"
    torch.save(dict(**{a: b.cpu() for a, b in model.items()}, constant=initial.cpu()), weight)
    print("fit matched file-balanced potential coefficients", flush=True)
    frames = predictive_rows(H, model, initial)
    assert not frames.duplicated(IDS + ["arm", "lead"]).any()
    assert len(frames) == 372 * 20 * 8
    reports(frames)
    (ROOT / "receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), weights=digest(weight), ridge=RIDGE, constant=float(initial),
        native_evaluations_during_fit_and_score=0, rows=len(frames),
        roles={r: identity(r) for r in FIT + VALID},
    ), indent=2) + "\n")
    print("scored", len(frames), "physical lead rows.", flush=True)


if __name__ == "__main__":
    main()
