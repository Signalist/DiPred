"""Compare complete-horizon learned states, matched references and physical-time bands."""

import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import OUT as FIT, ROOT, save_receipt
from fit_measured_scope import OUT as BASE, STEPS
from horizon_state import MODES
from initial_inputs import ROOT as PREV
from matched_reference import NAMES as JOINT, OUT as JOINT_DIR
from physical_scores import fit_scores
from sampling_context.score_context import boot, gain
from score_components import checked
from score_external import GZIP

REFS = {
    BASE / "42": ("native", "simple_refit", "ordinary_ridge", "source_oof_simplex", "measured_mean"),
    PREV / "persistence": ("fitted_seed_persistence", "fitted_motion_persistence"),
    PREV / "frame_reference": ("frame_coefficients", "frame_coefficients_zero_mean"),
    JOINT_DIR: JOINT,
}
NAMES = {
    "native": "Native DiPred", "simple_refit": "SimpleRes", "fixed_motion": "Frozen direct",
    "seed_only": "Learned first frame", "frame_coefficients": "Source directional fit",
    "fitted_seed_persistence": "Source persistence", "joint_by_rate_lead": "Matched source joint fit",
    "physical_seed": "Physical lead state", "index_seed": "Frame lead state",
}


def reference_table():
    frames = []
    for directory, modes in REFS.items():
        v = checked(directory, "physical_leads.csv.gz")
        g = v[v.arm.isin(modes)].copy()
        assert set(g.arm) == set(modes)
        assert not g.duplicated(["scope", "file", "rate", "boundary", "lead", "arm"]).any()
        frames.append(g.assign(checkpoint=0, seed=0))
    return pd.concat(frames, ignore_index=True)


def plot(raw, out):
    curves = []
    chosen = raw[raw.arm.isin(NAMES) & raw.checkpoint.isin((0, STEPS[-1]))]
    for (scope, rate), group in chosen.groupby(["scope", "rate"]):
        frame = group.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert frame.index.tolist() == list(range(1, 21)) and not frame.isna().any().any()
        render(frame, NAMES, out / f"{scope}_{rate}")
        curves.append(frame.reset_index().assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(out / "curves.csv", index=False)
    figs = sorted(out.glob("*.png"))
    assert len(figs) == 8 and all(Image.open(p).size == (1500, 600) for p in figs)


def interval_raw(raw, pairs):
    epoch = raw[raw.checkpoint.isin((0, STEPS[-1]))]
    bands = {"frames_2_5": epoch.lead.between(2, 5), "first_120ms_after_first": epoch.seconds.le(.1200001) & epoch.lead.gt(1),
             "120ms_to_240ms": epoch.seconds.gt(.1200001) & epoch.seconds.le(.2400001),
             "after_240ms": epoch.seconds.gt(.2400001), "last_five": epoch.lead.ge(16)}
    rows = []
    for label, mask in bands.items():
        for (scope, rate), group in epoch[mask].groupby(["scope", "rate"]):
            overall = group.groupby(["group", "file", "arm"]).mse.mean().unstack("arm")
            for arm, ref in pairs:
                if {arm, ref} <= set(overall):
                    rows.append(dict(band=label, scope=scope, rate=rate, arm=arm, reference=ref,
                                     **boot(overall[[arm, ref]], gain)))
    return pd.DataFrame(rows)


def common_score(raw, pairs):
    rows = []
    for (scope, time), group in raw.groupby(["scope", "physical_lead_s"]):
        for metric in ("fast_mse", "slow_mse", "fast_slow_mse"):
            points = group.groupby(["group", "file", "arm"])[metric].mean().unstack("arm")
            for arm, ref in pairs:
                if {arm, ref} <= set(points):
                    rows.append(dict(scope=scope, physical_lead_s=time, metric=metric, arm=arm, reference=ref,
                                     **boot(points[[arm, ref]], gain)))
    return pd.DataFrame(rows)


def run(seeds):
    out = ROOT / "score" / "_".join(map(str, seeds))
    out.mkdir(exist_ok=True, parents=True)
    refs = reference_table()
    fits, common, keys = [], [], ["scope", "file", "boundary", "rate", "lead"]
    first_parity = {}
    for seed in seeds:
        path = FIT / str(seed)
        frame = checked(path, "physical_leads.csv.gz")
        fits.append(frame)
        common.append(checked(path, "common_times.csv").assign(seed=seed))
        full = frame[frame.lead.eq(1) & frame.checkpoint.eq(STEPS[-1])]
        first = frame[frame.lead.eq(1) & frame.arm.eq("seed_only")][keys + ["mse"]]
        measured = full.merge(first, on=keys, validate="many_to_one")
        first_parity[str(seed)] = float((measured.mse_x - measured.mse_y).abs().max())
        assert first_parity[str(seed)] == 0
    raw = pd.concat([*fits, refs], ignore_index=True)
    raw_keys = ["scope", "file", "boundary", "rate", "arm", "seed", "checkpoint"]
    assert not raw.duplicated(raw_keys + ["lead"]).any()
    assert raw.groupby(raw_keys).lead.nunique().eq(20).all()
    focus = ("physical_seed", "index_seed", "joint_by_rate_lead")
    pairs = [
        *(("physical_seed", r) for r in (*MODES[1:], "physical_seed_reset")),
        *((a, r) for a in focus for r in ("native", "simple_refit", "fixed_motion", "seed_only",
                                         "frame_coefficients", "fitted_seed_persistence", "ordinary_ridge",
                                         "source_oof_simplex")),
        *((a, "joint_by_rate_lead") for a in focus[:2]),
        ("joint_physical_spline", "joint_index_spline"),
        ("joint_physical_spline", "joint_by_rate_lead"),
    ]
    table = fit_scores(raw, pairs, STEPS)
    table.to_csv(out / "paired.csv", index=False)
    for seed, frame in zip(seeds, fits):
        single = table if len(seeds) == 1 else fit_scores(pd.concat((frame, refs), ignore_index=True), pairs, (STEPS[-1],))
        single.to_csv(out / f"paired_seed{seed}.csv", index=False)
    all_common = pd.concat(common, ignore_index=True)
    common_score(all_common, [("physical_seed", a) for a in ("index_seed", "physical_motion", "seed_only", "fixed_motion")]).to_csv(out / "common_paired.csv", index=False)
    interval_raw(raw, pairs).to_csv(out / "interval_paired.csv", index=False)
    raw.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    fields = ["mse", "mean_field", "dynamic", "lag1", "lag4", "fluctuation", "fluct_corr", "first", "early5", "late5"]
    files = raw.groupby(["scope", "group", "file", "rate", "arm", "seed", "checkpoint"], as_index=False)[fields].mean()
    files.to_csv(out / "file_scores.csv", index=False)
    plot(raw, out)
    save_receipt(out, "receipt.json", code=sha_file(__file__), fits={str(s): sha_file(FIT / str(s) / "receipt.json") for s in seeds},
                 references={p.parent.name + "/" + p.name: sha_file(p / "receipt.json") for p in REFS},
                 first_frame_max_mse_difference=first_parity, new_native_denoises=0, new_confirmation_opened=0)
    chosen = table.query("view=='full' and metric=='mse' and rate==0 and checkpoint==480")
    print(chosen[["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 7, 109), default=[42])
    args = parser.parse_args()
    run(args.seeds)
