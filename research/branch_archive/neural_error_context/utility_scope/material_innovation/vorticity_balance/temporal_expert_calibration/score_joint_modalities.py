"""Render the full forecast horizon against actual native and matched strong baselines."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from fit_joint_modalities import OUT as JOINT, STEPS
from measured_replay import OUT as MEASURED, STRONG
from physical_scores import fit_scores
from regime_data import CENTER, HISTORY
from score_calibration import full_references
from score_components import checked

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "joint_score"
LABELS = {
    "native": "Native DiPred", "simple_refit": "SimpleRes", "fixed_anchor": "Frozen strong reference",
    "joint_signed": "Joint signed errors", "joint_blank": "Joint no errors",
    "numeric_signed": "Numerical source only", "measured_signed": "Measured source only",
}


def main():
    source = checked(JOINT, "physical_leads.csv.gz")
    numerical, labels = full_references([42])
    fields = ("native", "simple_refit", CENTER, HISTORY, "source_history", "empirical")
    numerical = numerical[numerical.arm.isin(fields)]
    measured = checked(MEASURED, "physical_leads.csv.gz")
    measured = measured[measured.arm.isin((*fields, STRONG, "ordinary_ridge"))]
    rows = pd.concat([source, numerical, measured], ignore_index=True)
    pairs = [("joint_signed", r) for r in (*fields, STRONG, "fixed_anchor", "joint_blank", "joint_absolute",
              "numeric_signed", "measured_signed", "ordinary_ridge")]
    table = fit_scores(rows, pairs, STEPS)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "paired.csv", index=False)
    sample = rows[rows.arm.isin(LABELS) & rows.checkpoint.isin((0, STEPS[-1]))]
    curves = []
    for (scope, rate), frame in sample.groupby(["scope", "rate"]):
        pts = frame.groupby(["file", "lead", "arm"]).mse.mean().groupby(level=["lead", "arm"]).mean().unstack("arm")
        assert pts.index.tolist() == list(range(1, 21))
        render(pts, LABELS, OUT / f"{scope}_{rate}")
        curves.append(pts.reset_index().assign(scope=scope, rate=rate))
    p = pd.concat(curves)
    p.to_csv(OUT / "curves.csv", index=False)
    p.drop(columns="lead").groupby(["scope", "rate"]).mean().to_csv(OUT / "absolute_mse.csv")
    images = sorted(OUT.glob("*.png"))
    assert len(images) == 24 and all(Image.open(pic).size == (1500, 600) for pic in images)
    product = (*images, *(OUT / f for f in ("paired.csv", "curves.csv", "absolute_mse.csv")))
    write(OUT / "receipt.json", dict(code=sha_file(__file__), fit=sha_file(JOINT / "receipt.json"),
          measured=sha_file(MEASURED / "receipt.json"), references=labels, new_native_denoises=0,
          new_confirmation_opened=0, products={q.name: sha_file(q) for q in product}))
    print(table.query("checkpoint==480 & view=='full' & rate==0 & metric=='mse' & reference=='fixed_anchor'")[
        ["scope", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
