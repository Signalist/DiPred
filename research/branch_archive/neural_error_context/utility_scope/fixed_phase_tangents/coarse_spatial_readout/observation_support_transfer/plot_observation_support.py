"""Plot complete real 20-lead development results, with files weighted equally."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_phase import save
from stage_refinement_fields import filestamp


HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
PANELS = ("poitiers_real_mask", "measured_original_clean", "measured_expanded_clean")
NAMES = {
    "native": ("Native", "#585c69", ":"),
    "simple_refit": ("SimpleRes", "#a57552", ":"),
    "ordinary_ridge": ("Local ridge", "#16827f", "--"),
    "frozen_direct": ("Frozen direct", "#124e87", "-"),
    "direct_raw_interpolated": ("Old direct + past filling", "#835693", "--"),
    "clean_control": ("Clean-input head", "#414e9a", "--"),
    "gaps_and_visibility": ("Visibility head", "#bc4341", "-"),
    "random_gaps": ("Gap augmentation", "#cc8222", "--"),
}


def aggregate(raw, panel):
    df = raw.loc[raw.scope.eq(panel) & raw.checkpoint.eq(384)].copy()
    df = df[df.arm.isin(NAMES)][["file", "origin", "seed", "arm", "lead", "mse"]]
    if panel == "poitiers_real_mask":
        regional = pd.read_csv(HERE / "region_results" / "regional_leads.csv.gz")
        filled = regional[regional.arm.eq("direct_raw_interpolated")]
        filled = filled.groupby(["file", "origin", "seed", "arm", "lead"], as_index=False).mse.sum()
        df = pd.concat([df, filled], ignore_index=True)
    by_file = df.groupby(["file", "arm", "lead"], as_index=False).mse.mean()
    curve = by_file.groupby(["arm", "lead"], as_index=False).mse.mean()
    native = curve.loc[curve.arm.eq("native"), ["lead", "mse"]].rename(columns={"mse": "native_mse"})
    assert list(sorted(native.lead)) == list(range(1, 21))
    assert curve.groupby("arm").lead.nunique().eq(20).all()
    assert by_file.groupby("arm").file.nunique().eq(by_file.file.nunique()).all()
    curve = curve.merge(native, on="lead", validate="many_to_one")
    return curve.assign(native_gain_pct=100 * (1 - curve.mse / curve.native_mse), panel=panel)


def make(panel, curve, metric, name, label):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    for arm, (title, color, style) in NAMES.items():
        points = curve[curve.arm.eq(arm)]
        if not points.empty:
            ax.plot(points.lead, points[metric], label=title, color=color, linestyle=style, linewidth=1.7,
                    marker="o", markersize=2.5)
    ax.set(xlabel="Forecast lead (frames)", ylabel=label, xticks=np.arange(1, 21), xlim=(0.65, 20.35))
    if metric == "mse":
        ax.set_yscale("log")
    else:
        ax.axhline(0, linewidth=0.6, alpha=0.3, color="black")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_title({"poitiers_real_mask": "Poitiers / five original PIV files", "measured_original_clean":
                  "Original measured held groups", "measured_expanded_clean": "Expanded measured held groups"}[panel],
                 loc="left", weight="semibold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.15, top=0.76)
    fig.savefig(OUT / f"{panel}_{name}.png", facecolor="white")
    plt.close(fig)


def run():
    OUT.mkdir(exist_ok=True)
    leads = HERE / "mask_fit" / "leads.csv.gz"
    raw = pd.read_csv(leads, low_memory=False)
    groups = []
    for panel in PANELS:
        curve = aggregate(raw, panel)
        make(panel, curve, "mse", "mse", "Physical velocity MSE")
        make(panel, curve, "native_gain_pct", "native_gain", "MSE reduction vs Native (%)")
        groups.append(curve)
    pd.concat(groups, ignore_index=True).to_csv(OUT / "plotted_points.csv", index=False)
    save(OUT, code=filestamp(__file__), source=filestamp(leads), leads=20, pixels=[1500, 600])


if __name__ == "__main__":
    run()
