"""Summarize grouped age effects and draw all actual 20-frame forecast leads."""

from fit_driven import OUT as DRIVEN

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_age_probe import OUT as PROBE, ROOT
from fit_horizon_state import save_receipt
from frozen_blend import BASE
from score_components import checked

OUT = ROOT/"age_summary"
LABELS = {"native":"Native DiPred", BASE:"Frozen developed blend",
          "earlier_signed":"Earlier observed signed", "earlier_motion":"Earlier matched motion",
          "recent_signed":"Recent observed signed", "recent_motion":"Recent matched motion",
          "recent_swapped":"Recent time-swapped sign"}


def age_group_intervals(x, master):
    keys = ["medium","rate","split","clock","horizon_s"]
    labels = [k for k in x if k.endswith("_pp")]
    identity = master[["medium","file","group"]].drop_duplicates()
    assert not identity.duplicated(["medium","file"]).any()
    frame = x.merge(identity, on=["medium","file"],validate="many_to_one")
    summary = []
    rng = np.random.default_rng(10607)
    for coord,group in frame.groupby(keys):
        a = group.groupby("group")[labels].sum().to_numpy()
        n = group.groupby("group").size().to_numpy()
        draw = rng.integers(0,len(n),size=(2400,len(n)))
        dif = a[draw].sum(1)/n[draw].sum(1,keepdims=True)
        low,high = np.quantile(dif,[.025,.975],axis=0)
        for label,lo,hi in zip(labels,low,high):
            summary.append(dict(zip(keys,coord),metric=label,average_pp=group[label].mean(),
                                group_lo=lo,group_hi=hi,groups=len(n),files=len(group)))
    return pd.DataFrame(summary)


def run():
    OUT.mkdir(exist_ok=True)
    points = checked(PROBE,"physical_leads.csv.gz")
    native = checked(DRIVEN/"42_240","physical_leads.csv.gz").query('arm=="native"')
    data = pd.concat((points[points.arm.isin(LABELS)],native),ignore_index=True)
    plots = []
    for (scope,rate), table in data.groupby(["scope","rate"]):
        v = table.groupby(["arm","lead","file"]).mse.mean().groupby(level=[0,1]).mean().unstack("arm")
        assert v.index.tolist() == list(range(1,21))
        render(v,LABELS,OUT/f"{scope}_{rate}")
        plots.append(v.reset_index().assign(scope=scope,rate=rate))
    pd.concat(plots,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    all_obs = checked(PROBE,"observed_backtests.csv.gz")
    keys = ["medium","split","rate","horizon_s","age_set","age_s"]
    observed = (all_obs.groupby([*keys,"file"])[["mse","persistence_mse"]].mean()
                .groupby(level=keys).mean().reset_index())
    observed["vs_persistence_pct"] = 100*(1-observed.mse/observed.persistence_mse)
    observed.to_csv(OUT/"auxiliary_skill.csv",index=False)
    contrast = age_group_intervals(checked(PROBE,"age_contrast_by_file.csv"),all_obs)
    contrast.to_csv(OUT/"innovation_group_intervals.csv",index=False)
    figures = list(OUT.glob("*.png"))
    assert len(figures)==8 and all(Image.open(x).size==(1500,600) for x in figures)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),probe=sha_file(PROBE/"receipt.json"),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(contrast.query('split=="held" and clock=="common_04" and horizon_s==.04 and metric=="age_by_direction_vs_motion_pp"')[
        ["medium","rate","average_pp","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
