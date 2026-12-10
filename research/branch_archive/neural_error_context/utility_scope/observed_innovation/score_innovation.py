"""Score both fixed-anchor forecasts and the actual pre-update observation predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from coverage_splits import CYLINDER
from fit_innovation import HERE, SCREEN, restore, take
from history_basis import native_defaults
from innovation_model import ANCHORS, MODES
from kinematics_data import device, digest
from local_data import load_pool
from physical_metrics import rows as physical_rows
from readout_data import VALID
from score_calibrator import METRICS, REFS
from score_directions import IDS, PRIOR


GROUP = ["anchor", "role", "domain", "file", "rate", "seed", "arm"]
REFERENCES = ("fixed", *MODES, "signed_reset", "native", "simple_refit", "strong_direct", "strong_H",
              "strong_state_history", "ordinary_logit", "ordinary_ridge", "adapt_matrix", "empirical",
              "balanced_global", "balanced_local")
LABELS = dict(native="Native DiPred", fixed="Frozen anchor", signed="Signed innovation",
              motion="Observed motion", absolute="Absolute innovation", shifted="Shifted innovation")
LOCAL = HERE.parent / "local_complementarity/balanced/physical_leads.csv.gz"


def obs_rows(tags, y, given, movement):
    error = y - given
    mse = error.square().mean((1, 3, 4))
    capacity = movement.square().mean((1, 3, 4))
    product = (error * movement).mean((1, 3, 4))
    similarity = product / (mse * capacity).clamp_min(1e-24).sqrt()
    packed = torch.stack((mse, capacity, similarity), -1).tolist()
    return [dict(row, step=t+2, auxiliary_mse=r, motion_energy=c, innovation_motion_cosine=k)
            for row, seq in zip(tags, packed) for t, (r, c, k) in enumerate(seq)]


@torch.inference_mode()
def evaluate(pool, frame, fitted):
    forecast_records, observations = [], []
    for pos in range(0, len(frame), 12):
        sl = slice(pos, pos + 12)
        x, h, combo, q, y = take(pool, sl)
        info = frame.iloc[sl].to_dict("records")
        bases = dict(zip(ANCHORS, (h, combo)))
        for s, models in fitted.items():
            headers = [dict(r, seed=s) for r in info]
            for anchor, c in bases.items():
                tags = [dict(a, anchor=anchor) for a in headers]
                forecast_records.extend(physical_rows(tags, "fixed", c, y, c))
            held = x[:, :, 1:]
            last = x[:, :, :-1]
            movement = held - last
            slope = torch.cat((last[:, :, :1], 2*last[:, :, 1:] - last[:, :, :-1]), 2)
            observations.extend(obs_rows([dict(r, arm="persistence") for r in headers], held, last, movement))
            observations.extend(obs_rows([dict(r, arm="linear_motion") for r in headers], held, slope, movement))
            for mode, (model, _) in models.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    forecast, o, state, _ = model(x, h, combo, q)
                    if mode == "signed":
                        reset, _ = model.forecast(torch.zeros_like(state), x[:, :, -1:], h, combo, q)
                for anchor, c in bases.items():
                    tags = [dict(a, anchor=anchor) for a in headers]
                    marks = physical_rows(tags, mode, forecast[anchor], y, c)
                    if mode == "signed":
                        state_difference = forecast[anchor] - reset[anchor]
                        power = state_difference.square().mean((1, 3, 4))
                        useful = (state_difference * (y-reset[anchor])).mean((1, 3, 4))
                        stats = torch.stack((power, useful), -1).flatten(0, 1).tolist()
                        marks = [dict(row, state_delta_mse=en, state_delta_dot=d)
                                 for row, (en, d) in zip(marks, stats)]
                        forecast_records.extend(physical_rows(tags, "signed_reset", reset[anchor], y, c))
                    forecast_records.extend(marks)
                observations.extend(obs_rows([dict(r, arm=mode) for r in headers], held, o, movement))
    return pd.DataFrame(forecast_records), pd.DataFrame(observations)


def plots(data, root):
    file = data.groupby(GROUP + ["lead"]).mse.mean()
    curves = file.groupby(level=["anchor", "domain", "rate", "seed", "arm", "lead"]).mean().reset_index()
    curves.to_csv(root / "curves.csv", index=False)
    for (anchor, domain, rate), block in curves.groupby(["anchor", "domain", "rate"]):
        if domain in ("source", CYLINDER):
            draw = block[block.arm.isin(LABELS)].groupby(["lead", "arm"]).mse.mean().unstack("arm")
            render(draw, {a: b for a, b in LABELS.items() if a in draw}, root / f"{anchor}_{domain}_r{rate}")


def report(future, obs, root):
    assert not future.duplicated(IDS + ["anchor", "seed", "lead", "arm"]).any()
    assert not obs.duplicated(IDS + ["seed", "step", "arm"]).any()
    future.to_csv(root / "physical_leads.csv.gz", index=False)
    obs.to_csv(root / "observed_leads.csv.gz", index=False)

    prior = pd.read_csv(PRIOR, low_memory=False)
    refs = prior[prior.arm.isin(REFS) & prior.seed.eq(42)].drop(columns="seed")
    local = pd.read_csv(LOCAL, low_memory=False)
    key = IDS + ["lead"]
    a = local[local.arm.isin(("global_lead", "local_dynamic"))].copy()
    a["arm"] = a.arm.replace({"global_lead": "balanced_global", "local_dynamic": "balanced_local"})
    refs = pd.concat((refs, a.drop(columns="seed")))
    current = future[future.arm.eq("fixed")]
    for name, label in (("ordinary", "fixed_combo"), ("strong_history", "fixed_history")):
        spot = local[local.arm.eq(label)]
        grab = current[current.anchor.eq(name)].merge(spot[key + ["mse"]], on=key, validate="many_to_one")
        assert len(grab) == len(current[current.anchor.eq(name)])
        assert ((grab.mse_x - grab.mse_y).abs() <= 1e-9 + 1e-7 * grab.mse_y).all()
    data = pd.concat((future, current[key + ["anchor", "seed"]].merge(refs, on=key, validate="many_to_many")))
    stats = ["mse", "mean_field", "dynamic", "lag1", "lag4", "energy", "dot", "fluctuation", "fluct_corr"]
    f = data.groupby(GROUP)[stats].mean()
    for name, mask in (("first", data.lead.eq(1)), ("early5", data.lead.le(5)), ("late5", data.lead.ge(16))):
        f[name] = data[mask].groupby(GROUP).mse.mean()
    files = f.reset_index()
    files.to_csv(root / "files.csv.gz", index=False)
    out = []
    for (anchor, seed), frame in files.groupby(["anchor", "seed"]):
        cyl = frame[frame.domain.eq(CYLINDER)]
        groups = [("all_domains", frame), *frame.groupby("domain"),
                  *((f"cylinder_rate{r}", v) for r, v in cyl.groupby("rate"))]
        for cohort, block in groups:
            for arm in (*MODES, "signed_reset"):
                for ref in REFERENCES:
                    if arm == ref or not {arm, ref}.issubset(block.arm):
                        continue
                    for metric in (METRICS if arm == "signed" else ("mse", "lag1", "late5")):
                        if q := paired(block[block.arm.isin((arm, ref))], metric, "arm", arm, ref):
                            out.append(dict(anchor=anchor, seed=seed, cohort=cohort, arm=arm,
                                            reference=ref, metric=metric, **q))
    pd.DataFrame(out).to_csv(root / "paired.csv", index=False)
    plots(data, root)
    if "state_delta_mse" in future:
        sliced = future[future.arm.eq("signed")]
        by_lead = sliced.groupby(GROUP + ["lead"])[["state_delta_mse", "state_delta_dot"]].mean()
        by_lead.groupby(level=["anchor", "domain", "rate", "seed", "lead"]).mean().to_csv(
            root / "state_effects_by_lead.csv")

    aux = obs.groupby(["role", "domain", "file", "rate", "seed", "arm"]).auxiliary_mse.mean().reset_index()
    aux.to_csv(root / "observed_files.csv.gz", index=False)
    comparisons = []
    for seed, mix in aux.groupby("seed"):
        for name, block in [("all_domains", mix), *mix.groupby("domain")]:
            for mode in MODES:
                for ref in ("motion", "persistence", "linear_motion"):
                    if ref != mode and {ref, mode}.issubset(block.arm):
                        if result := paired(block, "auxiliary_mse", "arm", mode, ref):
                            comparisons.append(dict(seed=seed, cohort=name, arm=mode, reference=ref, **result))
    pd.DataFrame(comparisons).to_csv(root / "observed_paired.csv", index=False)


def main(a):
    device()
    native_defaults()
    pool, frame, notes = load_pool(VALID)
    del pool["error"]
    assert len(frame) == 372 and frame.groupby(["domain", "file"]).ngroups == 63
    fits = {n: {m: restore(a.output, n, m) for m in MODES if (a.output / str(n) / f"{m}.pt").is_file()}
            for n in a.seeds}
    assert all(fits.values())
    if a.reuse_predictions:
        f = pd.read_csv(a.output / "physical_leads.csv.gz", low_memory=False)
        o = pd.read_csv(a.output / "observed_leads.csv.gz", low_memory=False)
        assert set(f.seed) == set(a.seeds) and set(o.seed) == set(a.seeds)
    else:
        f, o = evaluate(pool, frame, fits)
    report(f, o, a.output)
    (a.output / "scores.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), provenance=notes, future_rows=len(f), observation_rows=len(o),
        original_baselines=digest(PRIOR), local_baselines=digest(LOCAL), new_native_calls=0,
        reloaded_physical_predictions=a.reuse_predictions,
        weights={f"{n}_{m}": info["weight"] for n, arms in fits.items() for m, (_, info) in arms.items()},
    ), indent=2) + "\n")
    print("Scored", len(f), "future physical leads and", len(o), "pre-update observed leads.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=(42,))
    p.add_argument("--output", type=Path, default=SCREEN)
    p.add_argument("--reuse-predictions", action="store_true")
    main(p.parse_args())
