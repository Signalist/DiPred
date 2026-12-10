"""Plot all twenty archived physical leads, with original files equally weighted."""

from pathlib import Path
import sys

import pandas as pd

from fit_phase import save
from kinematics_data import digest
from score_blend import read
from score_mixed_piv import HERE, OLDER, PIV, raw_view

sys.path.insert(0, str(HERE.parent / "support_match"))
from plot_support import render

OUT = HERE / "figures"
SEEDS = (42, 7, 109)
LABELS = {"native": "Native DiPred", "simple_refit": "SimpleRes refit",
          "numeric_one_native": "Numeric-only state", "full_one_native": "Mixed state",
          "full_parallel_native": "Mixed parallel", "measured_mean": "Measured mean",
          "expanded_motion": "Measured-trained motion"}


def run():
    OUT.mkdir(exist_ok=True)
    curves, receipts = [], {}
    for scope in PIV:
        p, links = raw_view(scope, SEEDS, ("full",))
        receipts[scope] = links
        current = p[p.arm.isin(LABELS) & p.checkpoint.eq(1440)]
        old = [read(OLDER / str(seed), "physical_leads.csv.gz") for seed in SEEDS]
        old = pd.concat(old, ignore_index=True)
        old = old[old.scope.eq(scope) & old.arm.eq("expanded_motion") & old.checkpoint.eq(480)]
        raw = pd.concat((current, old), ignore_index=True)
        keys = ["arm", "seed", "rate", "file", "lead"]
        files = raw.groupby(keys).mse.mean().reset_index()
        for rate, selected in files.groupby("rate"):
            actual = selected.groupby(["arm", "file", "lead"]).mse.mean().groupby(["arm", "lead"]).mean().unstack("arm")
            assert list(actual.index) == list(range(1, 21)) and set(actual.columns) == set(LABELS)
            panel = f"{scope}_rate{rate}"
            render(actual, LABELS, OUT / panel)
            correction = 100*(1-actual.div(actual.native, axis=0))
            ab = actual.reset_index().melt(id_vars="lead", value_name="mse")
            rel = correction.reset_index().melt(id_vars="lead", value_name="relative_to_native_pct")
            curves.append(ab.merge(rel, on=["lead", "arm"], validate="one_to_one").assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(OUT / "physical_curves.csv", index=False)
    save(OUT, code=digest(Path(__file__)), measured_scope_fits=receipts, seeds=list(SEEDS),
         physical_cadences_seconds=[.02,.04], raster_size=[1500,600])


if __name__ == "__main__":
    run()
