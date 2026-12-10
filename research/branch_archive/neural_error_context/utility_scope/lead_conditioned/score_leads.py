"""Score complete physical forecasts and the exact complementary lead sets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_leads import SCOPES
from fit_probe import targets
from kinematics_data import device, digest, physical
from lead_data import ARMS, HERE, fields, identity, select_inputs
from lead_model import LeadState, rank
from readout_data import VALID, frozen_state
from score_calibrator import METRICS, REFS
from score_differential import trace
from score_directions import IDS, PRIOR


GROUP = ["role", "domain", "file", "rate", "arm", "seed"]
DISPLAY = {
    "native": "Native",
    "simple_refit": "SimpleRes",
    "ordinary_logit": "Ordinary learned combination",
    "frozen_center": "Frozen strong state",
    "prior_phase": "Centre phase knots",
    "prefix": "Non-recurrent lead prefix",
    "recurrent1": "One-state recurrence",
    "recurrent4": "Four-state recurrence",
}


def model(folder, arm):
    path = folder / f"{arm}.pt"
    note = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == note["weights"]
    packed = torch.load(path, map_location="cpu")
    net = LeadState(*packed["dims"]).cuda().eval().requires_grad_(False)
    net.load_state_dict(packed["state"])
    return net, note["weights"]


def tables(raw, folder, scope, arms):
    window = raw.groupby(GROUP)
    metrics = ["mse", "dynamic", "mean_field", "lag1", "lag4", "energy", "dot",
               "fluctuation", "fluct_corr"]
    files = window[metrics].mean()
    for key, mask in (("first", raw.lead.eq(1)), ("early5", raw.lead.le(5)), ("late5", raw.lead.ge(16))):
        files[key] = raw[mask].groupby(GROUP).mse.mean()
    keys = ["role", "domain", "file"]
    groups = raw[keys].assign(group=pd.to_numeric(raw.group, errors="raise")).drop_duplicates()
    files = files.reset_index().merge(groups, on=keys, validate="many_to_one")
    files.to_csv(folder / "files.csv.gz", index=False)
    collections = [("full", files, METRICS)]
    numeric = raw[raw.role.eq("sim_validation")].copy()
    numeric["group"] = pd.to_numeric(numeric.group, errors="raise")
    common = (numeric.rate.eq(1) & numeric.lead.mod(2).eq(0)) | (numeric.rate.eq(2) & numeric.lead.le(10))
    for label, subset in (("shared", numeric[common]), ("unshared", numeric[~common])):
        pieces = subset.groupby(GROUP + ["group"]).mse.mean().reset_index()
        collections.append((label, pieces, ("mse",)))
    comparisons = []
    for segment, frame, measurements in collections:
        strata = [("all", frame), *list(frame.groupby("domain"))]
        if scope != "all":
            held = frame[targets(frame, scope)]
            strata += [("held", held), *((f"held_rate{rate}", data) for rate, data in held.groupby("rate"))]
        for name, subset in strata:
            have = set(subset.arm)
            refs = (*arms, "frozen_center", "prior_phase", "prior_vorticity", "native", "simple_refit",
                    "strong_direct", "empirical", "strong_H", "ordinary_logit")
            for arm in arms:
                for ref in refs:
                    if ref == arm or ref not in have:
                        continue
                    for key in measurements:
                        p = paired(subset, key, "arm", arm, ref)
                        if p:
                            comparisons.append(dict(segment=segment, cohort=name, arm=arm, reference=ref,
                                                    metric=key, **p))
    pd.DataFrame(comparisons).to_csv(folder / "paired.csv", index=False)
    plot = raw if scope == "all" else raw[targets(raw, scope)]
    curves = plot.groupby(GROUP + ["lead"]).mse.mean().groupby(
        level=["role", "domain", "rate", "arm", "seed", "lead"]
    ).mean().reset_index()
    curves.to_csv(folder / "curves.csv", index=False)
    for (domain, rate), rows in curves[curves.domain.isin(("numerical_cylinder", "source"))].groupby(["domain", "rate"]):
        t = rows[rows.arm.isin(DISPLAY)].pivot(index="lead", columns="arm", values="mse")
        render(t, {a: n for a, n in DISPLAY.items() if a in t}, folder / f"{domain}_rate{rate}")


def historical(scope, seed):
    saved = [
        (HERE.parent / "physical_clock" / f"phase_{scope}_{seed}" / "physical_leads.csv.gz",
         "center_full", "prior_phase"),
        (HERE.parent / "vorticity_phase" / "screen" / f"{scope}_42" / "physical_leads.csv.gz",
         "paired_phase", "prior_vorticity"),
    ]
    comparisons = []
    identities = {}
    for path, old, label in saved:
        if not path.is_file() and label == "prior_phase":
            path = path.parent.parent / f"phase_{scope}_42" / path.name
        if path.is_file():
            raw = pd.read_csv(path, low_memory=False)
            comparisons.append(raw.loc[raw.arm.eq(old)].assign(arm=label, seed=seed))
            identities[label] = digest(path)
    return comparisons, identities


@torch.inference_mode()
def score(out, scopes, seeds, arms):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    roots = {(s, k): out / f"{s}_{k}" for s in scopes for k in seeds}
    heads = {key: {arm: model(folder, arm) for arm in arms} for key, folder in roots.items()}
    saved = {key: [] for key in roots}
    frozen = frozen_state()
    for role in VALID:
        for meta, center, truth, scale, (u, v), tokens in fields(role, frozen):
            base, y = physical(center), physical(truth)
            zero = torch.zeros_like(base)
            for key, models in heads.items():
                marks = [dict(r, seed=key[1]) for r in meta]
                anchored = trace(marks, "frozen_center", base, y, base, zero, zero)
                saved[key].extend(dict(r, lead_energy=0., lead_alignment=0.) for r in anchored)
                for arm, (net, _) in models.items():
                    context, local = select_inputs(*tokens, arm)
                    z, state = net(context, local, scale, rank(arm))
                    d = physical(z[..., 0, None] * u + z[..., 1, None] * v)
                    energy = d.square().mean((1, 3, 4))
                    align = (d * (y - base)).mean((1, 3, 4))
                    spread = state.var(dim=-1, unbiased=False).mean((2, 3))
                    quantities = torch.stack((energy, align, spread), -1).flatten(0, 1).cpu().numpy()
                    rows = trace(marks, arm, base + d, y, base, zero, d)
                    saved[key].extend(dict(r, lead_energy=e, lead_alignment=a, state_variance=v)
                                      for r, (e, a, v) in zip(rows, quantities))
    old = pd.read_csv(PRIOR, low_memory=False)
    old = old[old.seed.eq(42) & old.arm.isin(REFS)]
    for (scope, seed), items in saved.items():
        raw = pd.DataFrame(items)
        folder = roots[scope, seed]
        ids = IDS + ["lead"]
        assert not raw.duplicated(ids + ["arm"]).any()
        refs, ref_identity = historical(scope, seed)
        keys = raw.loc[raw.arm.eq("frozen_center"), ids]
        assert all(len(keys.merge(r[ids], on=ids, validate="one_to_one")) == len(keys) for r in refs)
        raw.to_csv(folder / "physical_leads.csv.gz", index=False)
        tables(pd.concat((raw, old.assign(seed=seed), *refs), ignore_index=True), folder, scope, arms)
        (folder / "scores.json").write_text(json.dumps(dict(
            code=digest(Path(__file__)), native_calls=0, weights={a: w for a, (_, w) in heads[scope, seed].items()},
            validation={r: identity(r) for r in VALID}, rows=len(raw), prior=digest(PRIOR),
            historical=ref_identity, arms=list(arms),
        ), indent=2) + "\n")
        print(scope, seed, len(raw), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes", nargs="+", choices=SCOPES, default=("all", "cylinder_high"))
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--output", type=Path, default=HERE / "screen")
    args = p.parse_args()
    score(args.output, args.scopes, args.seeds, args.arms)
