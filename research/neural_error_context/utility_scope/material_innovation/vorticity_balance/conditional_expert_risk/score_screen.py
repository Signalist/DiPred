"""Score alternative two-expert actions using the same original files and reference point."""

import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_joint_risk import ROOT
from fit_mode_components import ARMS as MODAL, ROOT as MODES
from fit_projected_support import ARMS as PROJECTED, ROOT as PROJECTS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_medium import METRICS, phases
from score_window import assert_common

NAMES.update(mean_dynamic="Separate window mean and changes", two_halves="Matched temporal split",
             mean_dynamic_empty="Separate modes without support", source_mean_dynamic="Source-fitted low-rank modes",
             signed_projection="Signed support projection", unsigned_projection="Absolute projection",
             motion_projection="Matched observed motion", mismatched_projection="Spatially mismatched projection",
             source_inverse="Frozen inverse MSE", source_lead_blend="Fixed source lead blend")


def run(kind):
    if kind == "projected":
        folder, arms, base = PROJECTS, PROJECTED, "source_inverse"
        v = "signed_projection"
        comparisons = [(v, k) for k in arms[1:]]
    else:
        folder, arms, base = MODES, MODAL, "source_lead_blend"
        v = "mean_dynamic"
        comparisons = [(v, k) for k in ("two_halves", "mean_dynamic_empty", "source_mean_dynamic", "source_two_halves")]
    run_dir = folder / "42_480"
    x = checked(run_dir, "physical_leads.csv.gz")
    earlier = ROOT / "fits" / "42_960"
    old = checked(earlier, "physical_leads.csv.gz")
    key = ["scope", "file", "boundary", "group", "rate", "seed", "lead"]
    actual = x[x.arm.eq(base)].set_index(key).mse.sort_index()
    expected = old[old.arm.eq(base)].set_index(key).mse.sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-8)
    add = {"source_lead_blend", "source_inverse", "native", "average", "native_neural", "history_neural"} - {base}
    out = folder / "score"
    out.mkdir(exist_ok=True, parents=True)
    table = pd.concat((x, old[old.arm.isin(add)]), ignore_index=True)
    assert_common(table)
    pairs = [(a, base) for a in arms]
    pairs.extend((v, a) for a in ("source_lead_blend", "source_inverse", "average", "native_neural") if a != base)
    if kind == "modal":
        pairs.extend((a, base) for a in ("source_mean_dynamic", "source_two_halves"))
        o = checked(run_dir, "oracle_leads.csv.gz")
        upper = pd.concat((x[x.arm.eq(base)], o), ignore_index=True)
        fit_scores(upper, [(a, base) for a in sorted(set(o.arm))], [0]).to_csv(
            out / "descriptive_bounds.csv", index=False
        )
    p = fit_scores(table, [*pairs, *comparisons], [240, 480])
    p.to_csv(out / "paired.csv", index=False)
    phases(table).to_csv(out / "file_scores.csv", index=False)
    dims = ["scope", "rate", "arm", "checkpoint"]
    table.groupby(dims + ["file"])[list(METRICS)].mean().groupby(level=[0, 1, 2, 3]).mean().to_csv(
        out / "absolute_scores.csv"
    )
    u = checked(run_dir, "signed_utility.csv.gz")
    dims = ["scope", "rate", "arm", "variant", "region"]
    u.groupby(dims + ["file"])[["reference_mse", "twice_alignment", "energy", "updated_mse"]].mean().groupby(
        level=[0, 1, 2, 3, 4]).mean().to_csv(out / "signed_utility.csv")
    curves(table, out, 480, {"native", "source_inverse", "source_lead_blend", *arms})
    save_receipt(out, "receipt.json", code=sha_file(__file__), baseline=sha_file(earlier / "receipt.json"),
                 results=sha_file(run_dir / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    shown = p.query("view=='full' and rate==0 and scope=='measured_original' and checkpoint==480")
    print(shown[shown.metric.eq("mse")][["arm", "reference", "effect_pct", "group_lo", "group_hi"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("screen", choices=("modal", "projected"))
    args = cli.parse_args()
    run(args.screen)
