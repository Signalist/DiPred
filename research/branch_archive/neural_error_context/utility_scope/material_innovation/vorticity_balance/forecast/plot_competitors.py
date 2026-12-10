"""Draw complete physical-lead curves for the frozen competitive smoothing study."""

import json
from pathlib import Path

import pandas as pd

from analyze_alignment import render
from data import HERE
from kinematics_data import digest

OUT = HERE / "smoothing_scope"
LABELS = dict(native="Native DiPred", midpoint="Fixed midpoint", midpoint_space="Spatial readout",
              history_endpoint_space="History spatial readout", midpoint_time="Temporal readout",
              midpoint_native_space="Native spatial direction", midpoint_space_wrong="Spatial mismatch")


def main():
    a = pd.read_csv(OUT/"physical_leads.csv.gz")
    b = pd.read_csv(HERE/"results/full/physical_leads.csv.gz", usecols=["panel","rate","file","lead","arm","mse"])
    keys = ["panel","rate","file","lead","arm"]
    raw = pd.concat([a[[*keys,"mse"]],b[b.arm.eq("native")]])
    file = raw.groupby(keys).mse.mean()
    time = file.groupby(level=["panel","rate","lead","arm"]).mean().reset_index()
    time.to_csv(OUT/"curves.csv",index=False)
    for (panel,rate),frame in time.groupby(["panel","rate"]):
        curve = frame.pivot(index="lead",columns="arm",values="mse")
        assert len(curve) == 20 and list(curve.index)==list(range(1,21))
        render(curve,LABELS,OUT/f"{panel}_rate{rate}")
    stamp = dict(code=digest(Path(__file__)),scope=digest(OUT/"receipt.json"),physical_leads=20,
                 figure_count=len(list(OUT.glob("*.png"))),aspect="5:2")
    assert stamp["figure_count"]==8
    (OUT/"plot_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__ == "__main__":
    main()
