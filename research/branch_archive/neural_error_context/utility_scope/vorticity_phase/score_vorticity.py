"""Score real velocity trajectories for each matched phase readout."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_probe import targets
from fit_vorticity import SCOPES, coefficients
from kinematics_data import device, digest, physical
from readout_data import VALID, frozen_state
from score_calibrator import METRICS, REFS
from score_differential import trace
from score_directions import IDS, PRIOR
from train_clock import KnotReadout
from vorticity_condition import ARMS, HERE, feature_identity, records


GROUP = ["role", "domain", "file", "rate", "arm", "seed"]
DISPLAY = {
    "native": "Native",
    "simple_refit": "SimpleRes",
    "ordinary_logit": "Ordinary learned combination",
    "frozen_center": "Frozen strong state",
    "prior_phase": "Previous centre phase",
    "paired_phase": "Paired vorticity phase",
    "displaced_support": "Displaced support",
    "unsigned_support": "Unsigned support",
}


def read_head(folder, arm):
    path = folder / f"{arm}.pt"
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == receipt["weights"]
    weights = torch.load(path, map_location="cpu")
    net = KnotReadout(weights["width"]).cuda().eval().requires_grad_(False)
    net.load_state_dict(weights["state"])
    return net, receipt["weights"]


def comparisons(files, scope, arms, metrics=METRICS):
    groups = [("all", files), *list(files.groupby("domain"))]
    if scope != "all":
        kept_out = files[targets(files, scope)]
        groups.append(("held", kept_out))
        groups.extend((f"held_rate{rate}", data) for rate, data in kept_out.groupby("rate"))
    output = []
    for cohort, data in groups:
        for arm in arms:
            for ref in ARMS + ("frozen_center", "prior_phase", "native", "simple_refit",
                               "strong_direct", "empirical", "strong_H", "ordinary_logit"):
                if ref == arm or ref not in set(data.arm):
                    continue
                for metric in metrics:
                    value = paired(data, metric, "arm", arm, ref)
                    if value:
                        output.append(dict(cohort=cohort, arm=arm, reference=ref, metric=metric, **value))
    return pd.DataFrame(output)


def summarize(raw, folder, scope):
    groups = raw.groupby(GROUP)
    files = groups[["mse", "dynamic", "mean_field", "lag1", "lag4", "energy", "dot",
                    "fluctuation", "fluct_corr"]].mean()
    for name, mask in (("first", raw.lead.eq(1)), ("early5", raw.lead.le(5)), ("late5", raw.lead.ge(16))):
        files[name] = raw[mask].groupby(GROUP).mse.mean()
    keys = ["role", "domain", "file"]
    group_ids = raw[keys + ["group"]].assign(group=pd.to_numeric(raw.group, errors="raise")).drop_duplicates()
    files = files.reset_index().merge(group_ids, on=keys, validate="many_to_one")
    files.to_csv(folder / "files.csv.gz", index=False)
    comparisons(files, scope, ARMS).to_csv(folder / "paired.csv", index=False)
    data = raw if scope == "all" else raw[targets(raw, scope)]
    curves = data.groupby(GROUP + ["lead"]).mse.mean().groupby(
        level=["role", "domain", "rate", "arm", "seed", "lead"]
    ).mean().reset_index()
    curves.to_csv(folder / "curves.csv", index=False)
    for (domain, rate), cohort in curves[curves.domain.isin(("numerical_cylinder", "source"))].groupby(["domain", "rate"]):
        t = cohort[cohort.arm.isin(DISPLAY)].pivot(index="lead", columns="arm", values="mse")
        render(t, DISPLAY, folder / f"{domain}_rate{rate}")
    numerical = raw[raw.role.eq("sim_validation")]
    common = (numerical.rate.eq(1) & numerical.lead.mod(2).eq(0)) | (numerical.rate.eq(2) & numerical.lead.le(10))
    reduced = numerical[common].assign(group=pd.to_numeric(numerical.group, errors="raise"))
    reduced = reduced.groupby(GROUP + ["group"]).mse.mean().reset_index()
    comparisons(reduced, scope, ("paired_phase",), ("mse",)).to_csv(
        folder / "paired_shared_physical.csv", index=False
    )


@torch.inference_mode()
def score(out, scopes, seeds):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    folders = {(s, k): out / f"{s}_{k}" for s in scopes for k in seeds}
    heads = {g: {arm: read_head(p, arm) for arm in ARMS} for g, p in folders.items()}
    saved = {g: [] for g in folders}
    frozen = frozen_state()
    for role in VALID:
        for rows, center, truth, scale, (u, v), context, knots, fields in records(role, frozen):
            base, y = physical(center), physical(truth)
            zero = torch.zeros_like(base)
            for (_, seed), rs in saved.items():
                rs.extend(trace([dict(r, seed=seed) for r in rows], "frozen_center", base, y, base, zero, zero))
            for key, models in heads.items():
                marked = [dict(r, seed=key[1]) for r in rows]
                for arm, (net, _) in models.items():
                    z = coefficients(net, context, fields[arm], scale, knots)
                    delta = physical(z[..., 0, None] * u + z[..., 1, None] * v)
                    saved[key].extend(trace(marked, arm, base + delta, y, base, zero, delta))

    old = pd.read_csv(PRIOR, low_memory=False)
    old = old[old.arm.isin(REFS) & old.seed.eq(42)]
    for (scope, seed), added in saved.items():
        folder = folders[scope, seed]
        baseline = HERE.parent / "physical_clock" / f"phase_{scope}_{seed}" / "physical_leads.csv.gz"
        previous = pd.read_csv(baseline, low_memory=False)
        previous = previous[previous.arm.eq("center_full")].assign(arm="prior_phase")
        raw = pd.DataFrame(added)
        assert not raw.duplicated(IDS + ["arm", "seed", "lead"]).any()
        key = IDS + ["lead"]
        assert len(raw[raw.arm.eq("frozen_center")].merge(previous, on=key, validate="one_to_one")) == len(previous)
        raw.to_csv(folder / "physical_leads.csv.gz", index=False)
        summarize(pd.concat((raw, previous, old.assign(seed=seed)), ignore_index=True), folder, scope)
        (folder / "scores.json").write_text(json.dumps(dict(
            scorer=digest(Path(__file__)), weights={a: w for a, (_, w) in heads[scope, seed].items()},
            sources={role: feature_identity(role) for role in VALID},
            prior_phase=digest(baseline), prior_refs=digest(PRIOR), rows=len(raw), native_calls=0,
        ), indent=2) + "\n")
        print(scope, seed, len(raw), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "screen")
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=("all", "cylinder_high"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42,))
    args = parser.parse_args()
    score(args.output, args.scopes, args.seeds)
