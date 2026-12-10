"""Score the Native innovation that is orthogonal to the fitted history increment."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from run_phase import PRIOR, SEEDS
from stage_refinement_fields import filestamp

from innovation_packets import NUM
from native_after_history import ASSAY, OUT, PEERS
from score_innovation_assay import METRICS, files, shared_clock
from score_phase_tangents import boot, gain


SIGNED = "native_after_history"
BASIS = ("native_orthogonal", "shifted_orthogonal")
LABELS = {
    "native": ("Native DiPred", "#777777"),
    "simple_refit": ("SimpleRes", "#9467bd"),
    "frozen": ("Strong point + history update", "#333333"),
    SIGNED: ("Add Native + signed support", "#0072a1"),
    "native_after_h_clock": ("Add Native + lead", "#dd8200"),
    "displaced_after_history": ("Add displaced Native", "#2a9a66"),
}
POINT_KEYS = ["group", "file", "origin", "rate", "seed", "lead"]


def read(folder, name):
    trusted(folder, name)
    return pd.read_csv(folder / name)


def join_scored_baselines(points, refs):
    assert not points.duplicated(POINT_KEYS + ["arm"]).any()
    reference_ids = points.loc[points.arm.eq("frozen"), POINT_KEYS]
    arms = sorted(refs.arm.unique())
    baseline = refs[POINT_KEYS + ["arm", *[x for x in METRICS if x in refs]]]
    joined = baseline.merge(reference_ids, on=POINT_KEYS, validate="many_to_one")
    assert len(joined) == len(reference_ids) * len(arms)
    assert not joined.duplicated(POINT_KEYS + ["arm"]).any()
    return pd.concat([points, joined], ignore_index=True)


def panels():
    for scope in SERIES:
        leads, upper, refs = [], [], []
        for seed in SEEDS:
            for fold in ((3,) if scope == SERIES[1] else (0, 1, 2)):
                job = OUT / str(seed) / str(fold)
                point = read(job, "leads.csv.gz")
                leads.append(point)
                upper.append(read(job, "oracle.csv.gz"))
                raw = read(PRIOR / "fits" / str(seed) / str(fold) / scope, "physical_leads.csv.gz")
                raw = raw[raw.checkpoint.eq(144) & raw.arm.isin(["native", "simple_refit", "ordinary_ridge", "motion_specialist"])]
                assert set(raw.input_sha256) == set(point.input_sha256)
                refs.append(raw)
        yield scope, join_scored_baselines(pd.concat(leads), pd.concat(refs)), pd.concat(upper)
    for scope in ("poitiers", "numeric"):
        job = OUT / scope
        assert trusted(job / "score", "leads.csv.gz")["issued"] == filestamp(job / "receipt.json")
        points = read(job / "score", "leads.csv.gz")
        ceiling = read(job / "score", "oracle.csv.gz")
        if scope == "poitiers":
            refs = read(PRIOR / "poitiers", "physical_leads.csv.gz")
            shared = refs.loc[refs.arm.isin(["native", "simple_refit", "ordinary_ridge"])]
            refs = pd.concat([shared.assign(seed=seed, rate=2) for seed in SEEDS])
        else:
            refs = pd.read_csv(NUM / "aligned_innovations" / "transfer" / "physical_leads.csv.gz")
            refs = refs.loc[refs.arm.isin(["native", "simple_refit", "strong_direct", "empirical", "fforma6"])]
        yield scope, join_scored_baselines(points, refs), ceiling


def clocks(p, scope):
    yield "full", p
    for rate, block in p.groupby("rate"):
        yield f"rate{rate}", block
    if scope != "poitiers":
        for rate, block in shared_clock(p).groupby("rate"):
            yield f"matched{rate}", block


def point_stats(p, scope):
    p = p.assign(first=p.mse.where(p.lead.eq(1)), early5=p.mse.where(p.lead.le(5)),
                 late5=p.mse.where(p.lead.ge(16)))
    rows = []
    pairs = {(a, "frozen") for a in PEERS}
    pairs.update((SIGNED, a) for a in p.arm.unique() if a != SIGNED)
    for clock, q in clocks(p, scope):
        metrics = ("mse",) if clock.startswith("matched") else METRICS
        for seed in (0, *SEEDS):
            per_file = files(q if not seed else q[q.seed.eq(seed)], ["arm"], metrics)
            for metric in metrics:
                wide = per_file[metric].unstack("arm")
                for lhs, rhs in sorted(pairs):
                    info = boot(wide[[lhs, rhs]], gain)
                    if info:
                        rows.append(dict(scope=scope, clock=clock, seed=seed, metric=metric,
                                         arm=lhs, reference=rhs, **info))
    return pd.DataFrame(rows)


def bounds(p, scope):
    rows = []
    for clock, q in clocks(p, scope):
        frame = files(q, ["arm"], ("oracle_mse", "reference", "rank", "cap"))
        for arm in BASIS:
            a = frame.xs(arm, level="arm")
            info = boot(a[["oracle_mse", "reference"]], gain)
            rows.append(dict(scope=scope, clock=clock, arm=arm, reference="frozen",
                             rank_two_coverage=a["rank"].mean(), cap=a.cap.mean(), **info))
        wide = frame.oracle_mse.unstack("arm")
        info = boot(wide[list(BASIS)], gain)
        rows.append(dict(scope=scope, clock=clock, arm=BASIS[0], reference=BASIS[1],
                         rank_two_coverage=frame["rank"].mean(), cap=frame.cap.mean(), **info))
    return pd.DataFrame(rows)


def curves(p, scope):
    labels = ["rate", "lead", "arm"]
    q = files(p, labels, ("mse",)).groupby(level=labels).mean().reset_index()
    q = q.merge(q[q.arm.eq("native")].rename(columns={"mse": "native_mse"})[labels[:2]+["native_mse"]],
                on=labels[:2], validate="many_to_one")
    q = q.merge(q[q.arm.eq("frozen")].rename(columns={"mse": "anchor_mse"})[labels[:2]+["anchor_mse"]],
                on=labels[:2], validate="many_to_one")
    return q.assign(scope=scope, native_gain_pct=100*(1-q.mse/q.native_mse),
                    anchor_gain_pct=100*(1-q.mse/q.anchor_mse))


def plot(curve, folder):
    for (scope, rate), panel in curve.groupby(["scope", "rate"]):
        for col, ylabel, suffix in (
            ("mse", "Physical velocity MSE", "mse"),
            ("native_gain_pct", "MSE reduction vs Native (%)", "correction"),
        ):
            fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
            for a, (name, color) in LABELS.items():
                frame = panel[panel.arm.eq(a)].sort_values("lead")
                assert frame.lead.tolist() == list(range(1, 21))
                ax.plot(frame.lead, frame[col], label=name, color=color,
                        lw=1.5, ls="--" if a in ("simple_refit", "frozen") else "-",
                        marker="o", ms=2.3)
            if col == "mse":
                ax.set_yscale("log")
            else:
                ax.axhline(0, lw=.5, color="#777777")
            ax.set(xlabel="Forecast frame", ylabel=ylabel, xticks=[1, 5, 10, 15, 20], xlim=(.8, 20.2))
            ax.grid(axis="y", alpha=.18)
            ax.legend(ncol=2, fontsize=8, frameon=False)
            path = folder / f"{scope}_rate{rate}_{suffix}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            with Image.open(path) as image:
                assert image.size == (1500, 600)


def run():
    summary = []
    for scope, p, o in panels():
        assert p.groupby(POINT_KEYS[:-1] + ["arm"]).lead.nunique().eq(20).all()
        loc = OUT / "comparison" / scope
        loc.mkdir(parents=True, exist_ok=True)
        paired = point_stats(p, scope)
        oracle = bounds(o, scope)
        paired.to_csv(loc / "paired.csv", index=False)
        oracle.to_csv(loc / "oracle.csv", index=False)
        fields = ("mse", "base", "energy", "alignment", "utility")
        files(p[p.arm.isin(["frozen", *PEERS])], ["arm"], fields).groupby(level="arm").mean().to_csv(loc / "physical_components.csv")
        summary.append(curves(p, scope))
        save(loc, scope=scope, source_calculation=filestamp(__file__), new_native_denoises=0, new_confirmation_opened=0)
        main = paired.query('clock=="full" and seed==0 and metric=="mse" and arm==@SIGNED')
        print(scope, main[["reference", "effect_pct", "reynolds_lo", "reynolds_hi"]].round(5).to_string(index=False), flush=True)
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    p = pd.concat(summary, ignore_index=True)
    p.to_csv(dest / "curves.csv", index=False)
    plot(p, dest)
    save(dest, code=filestamp(__file__), dimensions=[1500, 600], lead_count=20, figures=14)


if __name__ == "__main__":
    run()
