"""Compare matched joint features and their actual physical field corrections."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from fit_joint import load_model
from history_basis import XOnlyCenter, native_defaults
from joint_data import HERE, MODES, identity, windows
from kinematics_data import device, digest, physical
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR


BASE = ["scope", "centre", "role", "domain", "file", "rate", "seed", "arm"]
LABELS = dict(native="Native", centre="Frozen centre", final="Final forecasts",
              frame="Framewise stages", joint="Joint stages", mismatched="Time-mismatched stages")
REFERENCES = ("centre", *MODES, "joint_reset", "joint_energy_matched", "native", "simple_refit",
              "strong_direct", "strong_H", "strong_state_history", "ordinary_logit", "empirical")


def output(model, context, local, cues, scale, axes):
    # Match the exact fp16 rounding used by the packed cache.
    q = torch.cat((local.half(), cues.half()), -1).float()
    z, _ = model(context.half().float(), q, scale, 0)
    return z, physical(sum(z[..., i, None] * a for i, a in enumerate(axes)))


def details(rows, name, base, truth, delta, coef):
    prediction = base + delta
    items = physical_rows(rows, name, prediction, truth, base)
    en = delta.square().mean((1, 3, 4))
    aligned = (delta * (truth - base)).mean((1, 3, 4))
    actual = torch.stack((en, aligned, *coef.square().mean((2, 3)).sqrt().unbind(-1)), -1)
    dims = ("lead_energy", "lead_alignment", "z1_rms", "z2_rms", "z3_rms")
    return [dict(row, **dict(zip(dims, values)))
            for row, values in zip(items, actual.flatten(0, 1).tolist())]


@torch.inference_mode()
def evaluate(models):
    data = []
    history = XOnlyCenter()
    for role in VALID:
        for meta, y, scale, centres in windows(role, history):
            truth = physical(y)
            zero = torch.zeros_like(truth)
            silent = zero.new_zeros(len(zero), 20, 4, 8, 3)
            for centre, (base, context, local, cue, axes) in centres.items():
                centre_field = physical(base)
                for seed, heads in models.items():
                    rows = [dict(r, centre=centre, seed=seed, scope="full") for r in meta]
                    data.extend(details(rows, "centre", centre_field, truth, zero, silent))
                    fitted = {arm: output(model, context, local, cue[arm], scale, axes)
                              for arm, (model, _) in heads.items()}
                    if "joint" in heads and "mismatched" in cue:
                        model, _ = heads["joint"]
                        fitted["joint_reset"] = output(model, context, local, cue["mismatched"], scale, axes)
                    if "joint" in fitted and "frame" in fitted:
                        a, d = fitted["joint"]
                        _, frame = fitted["frame"]
                        want = frame.square().mean((1, 2, 3, 4), keepdim=True)
                        have = d.square().mean((1, 2, 3, 4), keepdim=True)
                        rate = (want / have.clamp_min(1e-20)).sqrt()
                        fitted["joint_energy_matched"] = (a * rate, d * rate)
                    for key, (z, d) in fitted.items():
                        data.extend(details(rows, key, centre_field, truth, d, z))
        print("scored joint development role", role, flush=True)
    return pd.DataFrame(data)


def draw_charts(data, root):
    g = data.groupby(BASE + ["lead"]).mse.mean()
    curve = g.groupby(level=["centre", "domain", "rate", "seed", "arm", "lead"]).mean().reset_index()
    curve.to_csv(root / "curves.csv", index=False)
    for (centre, domain, rate), group in curve.groupby(["centre", "domain", "rate"]):
        if domain in ("source", CYLINDER):
            subset = group[group.arm.isin(LABELS)].groupby(["lead", "arm"]).mse.mean().unstack("arm")
            render(subset, {a: k for a, k in LABELS.items() if a in subset},
                   root / f"{centre}_{domain}_r{rate}")


def report(raw, root):
    key = IDS + ["centre", "seed", "scope", "lead", "arm"]
    assert not raw.duplicated(key).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    prior = pd.read_csv(PRIOR, low_memory=False)
    refs = prior[prior.arm.isin(REFS) & prior.seed.eq(42)].drop(columns="seed")
    control = raw[raw.arm.eq("centre")]
    identity = IDS + ["lead"]
    ordinary = control[control.centre.eq("ordinary_logit")]
    point = refs[refs.arm.eq("ordinary_logit")][identity + ["mse"]]
    match = ordinary.merge(point, on=identity, validate="many_to_one")
    assert len(match) == len(ordinary) and (match.mse_x - match.mse_y).abs().max() < 2e-8
    history = control[control.centre.eq("strong_state_history")]
    history_source = HERE.parent / "true_history_control/learned_action/physical_leads.csv.gz"
    recorded = pd.read_csv(history_source, low_memory=False)
    frozen = recorded[recorded.arm.eq("centre") & recorded.scope.eq("all") & recorded.seed.eq(42)]
    match = history.merge(frozen[identity + ["mse"]], on=identity, validate="many_to_one")
    assert len(match) == len(history) and (match.mse_x - match.mse_y).abs().max() < 1e-9
    key = IDS + ["centre", "seed", "scope", "lead"]
    data = pd.concat([raw, control[key].merge(refs, on=IDS + ["lead"], validate="many_to_many")])
    vis = ["mse", "mean_field", "dynamic", "lag1", "lag4", "energy", "dot",
           "fluctuation", "fluct_corr", "lead_energy", "lead_alignment", "z1_rms", "z2_rms", "z3_rms"]
    grouped = data.groupby(BASE)[vis].mean()
    for name, keep in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16)),
                       ("last16", data.lead.ge(5))):
        grouped[name] = data[keep].groupby(BASE).mse.mean()
    f = grouped.reset_index()
    f.to_csv(root / "files.csv.gz", index=False)
    results = []
    for (centre, seed), block in f.groupby(["centre", "seed"]):
        cyl = block[block.domain.eq(CYLINDER)]
        groups = [("all_domains", block), *block.groupby("domain"),
                  *((f"cylinder_rate{r}", part) for r, part in cyl.groupby("rate"))]
        for region, rows in groups:
            available = set(rows.arm)
            for arm in [*MODES, "joint_reset", "joint_energy_matched"]:
                if arm not in available:
                    continue
                for ref in REFERENCES:
                    if ref == arm or ref not in available:
                        continue
                    x = rows[rows.arm.isin((arm, ref))]
                    metrics = (*METRICS, "last16") if arm == "joint" else ("mse", "lag1", "late5")
                    for metric in metrics:
                        if gain := paired(x, metric, "arm", arm, ref):
                            results.append(dict(centre=centre, seed=seed, cohort=region, arm=arm,
                                                reference=ref, metric=metric, **gain))
    pd.DataFrame(results).to_csv(root / "paired.csv", index=False)
    draw_charts(data, root)


def run(root, seeds, reuse):
    device()
    native_defaults()
    models = {seed: {a: load_model(root, seed, a) for a in MODES if (root / str(seed) / f"{a}.pt").is_file()}
              for seed in seeds}
    assert all(models.values())
    raw = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False) if reuse else evaluate(models)
    assert set(raw.seed) == set(seeds)
    report(raw, root)
    audit = dict(code=digest(Path(__file__)), prior=digest(PRIOR), roles={r: identity(r) for r in FIT + VALID},
                 new_native_calls=0, rows=len(raw), replayed_raw_prediction_rows=reuse,
                 weights={f"{n}_{a}": meta["weight"] for n, m in models.items() for a, (_, meta) in m.items()})
    (root / "scores.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("saved", len(raw), "physical lead rows.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--reuse-predictions", action="store_true")
    a = p.parse_args()
    run(a.output, a.seeds, a.reuse_predictions)
