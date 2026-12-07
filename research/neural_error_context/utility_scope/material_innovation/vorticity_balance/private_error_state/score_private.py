"""Report physical error, matched state contrasts and forecast sensitivity at every lead."""

import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import ROOT as PREVIOUS, save_receipt
from fit_measured_scope import STEPS
from fit_private import MODES, OUT, ROOT
from physical_scores import fit_scores
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw, reference_table

LABELS = {"native": "Native DiPred", "simple_refit": "SimpleRes", "fixed_motion": "Frozen direct",
          "seed_only": "Frozen first estimate", "joint_by_rate_lead": "Joint source fit",
          "recurrent_seed": "Recurrent private state", "parallel_seed": "Parallel state",
          "recurrent_motion": "Recurrent motion state", "parallel_motion": "Parallel motion state"}
PAIRS = (("recurrent_seed", "parallel_seed"), ("recurrent_motion", "parallel_motion"),
         ("recurrent_seed", "recurrent_motion"), ("parallel_seed", "parallel_motion"),
         ("recurrent_seed", "recurrent_seed_reset"), ("recurrent_seed", "recurrent_seed_erased"),
         ("recurrent_seed", "recurrent_stop"))
PRIOR = ("frozen_physical_seed", "frozen_signed_integral", "frozen_signed_parallel")
REFERENCES = ("native", "simple_refit", "ordinary_ridge", "source_oof_simplex", "fixed_motion",
              "seed_only", "joint_by_rate_lead", "fitted_seed_persistence", *PRIOR)
KEYS = ["scope", "file", "boundary", "rate", "lead"]


def compare_prior():
    old = checked(PREVIOUS / "fits/42", "physical_leads.csv.gz")
    fixed = checked(PREVIOUS / "innovations", "physical_leads.csv.gz")
    a = old.query("arm=='physical_seed' and checkpoint==480").assign(arm=PRIOR[0])
    b = fixed.query("arm in ['integrate_signed','parallel_signed'] and checkpoint==480").assign(
        arm=lambda x: x.arm.map({"integrate_signed": PRIOR[1], "parallel_signed": PRIOR[2]}),
    )
    return pd.concat((reference_table(), a, b), ignore_index=True).assign(checkpoint=0, seed=0)


def common_times(raw, pairs):
    epoch = raw[raw.checkpoint.isin((0,480))]
    common = epoch[(epoch.rate.eq(1) & epoch.lead.mod(2).eq(0)) | (epoch.rate.eq(2) & epoch.lead.le(10))].copy()
    common["physical_index"] = common.lead.where(common.rate.eq(2), common.lead//2)
    rows = []
    for (scope, frame, rate), table in common.groupby(["scope","physical_index","rate"]):
        risk = table.groupby(["group","file","arm"]).mse.mean().unstack("arm")
        for a,b in pairs:
            if {a,b} <= set(risk):
                rows.append(dict(scope=scope, seconds=frame*.04, rate=rate, arm=a, reference=b,
                                 **boot(risk[[a,b]], gain)))
    return pd.DataFrame(rows)


def verify_state_fit(physical, decomposition):
    both = decomposition.merge(physical.query("arm=='recurrent_seed' and checkpoint==480"),
                               on=KEYS+["seed"], validate="one_to_one")
    assert len(both) == len(decomposition)
    direct = both.mse_removed - both["dot"] + both.physical_energy
    parity = float((direct - both.mse).abs().max())
    assert parity < 1e-8
    return parity


def score(seeds, with_stop):
    out = ROOT / "score" / "_".join(map(str,seeds))
    out.mkdir(exist_ok=True, parents=True)
    references = compare_prior()
    frames, decomposition, notes = [], [], {}
    for seed in seeds:
        folder = OUT / "main" / str(seed)
        frame = checked(folder, "physical_leads.csv.gz")
        parts = checked(folder, "state_components.csv").assign(seed=seed)
        baseline = frame[frame.arm.eq("seed_only") & frame.lead.eq(1)]
        first = frame[~frame.arm.isin(("fixed_motion","seed_only")) & frame.lead.eq(1)]
        matched = first.merge(baseline[KEYS + ["mse"]], on=KEYS, validate="many_to_one")
        assert (matched.mse_x == matched.mse_y).all()
        frames.append(frame)
        decomposition.append(parts)
        notes[str(seed)] = sha_file(folder / "receipt.json")
    exp = pd.concat(frames, ignore_index=True)
    state = pd.concat(decomposition, ignore_index=True)
    parity = verify_state_fit(exp, state)
    if with_stop:
        for seed in seeds:
            folder = OUT / "credit" / str(seed)
            r = checked(folder, "physical_leads.csv.gz").query("arm=='recurrent_stop'")
            exp = pd.concat((exp,r), ignore_index=True)
            notes[f"stop_{seed}"] = sha_file(folder / "receipt.json")
    raw = pd.concat((exp, references), ignore_index=True)
    keys = ["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not raw.duplicated(keys + ["lead"]).any()
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    pairs = [*PAIRS, *((a,b) for a in MODES[:2] for b in REFERENCES)]
    stats = fit_scores(raw, pairs, STEPS)
    stats.to_csv(out / "paired.csv", index=False)
    for seed in seeds:
        table = raw[raw.seed.isin((0,seed))]
        r = fit_scores(table, pairs, (480,)) if len(seeds)>1 else stats
        r.to_csv(out / f"seed{seed}_paired.csv", index=False)
    interval_raw(raw, pairs).to_csv(out / "interval_paired.csv", index=False)
    common_times(raw, pairs).to_csv(out / "common_time_paired.csv", index=False)
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    ms = ["mse","mean_field","dynamic","lag1","lag4","first","early5","late5","fluctuation","fluct_corr"]
    raw.groupby(["scope","group","file","rate","arm","seed","checkpoint"],as_index=False)[ms].mean().to_csv(
        out / "file_scores.csv", index=False,
    )
    state["utility"] = state["dot"] - state.physical_energy
    state.groupby(["scope","rate","file","lead"])[["utility","physical_energy","dot","mse_removed"]].mean().groupby(
        level=["scope","rate","lead"],
    ).mean().reset_index().to_csv(out / "causal_utility.csv", index=False)
    view = raw[raw.arm.isin(LABELS) & raw.checkpoint.isin((0,480))]
    curves = []
    for (scope,rate), table in view.groupby(["scope","rate"]):
        per_file = table.groupby(["file","arm","lead"]).mse.mean()
        y = per_file.groupby(level=["arm","lead"]).mean().unstack("arm")
        assert y.index.tolist() == list(range(1,21))
        render(y,LABELS,out/f"{scope}_{rate}")
        curves.append(y.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    assert len(list(out.glob("*.png")))==8 and all(Image.open(p).size==(1500,600) for p in out.glob("*.png"))
    save_receipt(out, "receipt.json", code=sha_file(__file__), fits=notes, max_physical_risk_identity_gap=parity,
                 new_native_denoises=0, new_confirmation_opened=0)
    col = ["scope","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(stats.query("view=='full' and rate==0 and checkpoint==480 and metric in ['mse','dynamic']")[col]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, choices=(42,7,109), nargs="+", default=[42])
    p.add_argument("--with-stop", action="store_true")
    args = p.parse_args()
    score(args.seeds, args.with_stop)
