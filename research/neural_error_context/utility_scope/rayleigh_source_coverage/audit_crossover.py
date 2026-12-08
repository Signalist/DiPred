"""Attribute actual crossover effects to alignment and correction energy."""

from coverage_design import HERE, PHYSICAL, regime

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_regime_coverage import KEY, MODELS

STAGE = 480


def per_window(root):
    trusted(root,"physical_leads.csv.gz")
    trusted(root,"references.csv.gz")
    cols = ["arm","seed","checkpoint","mse","energy","dot"]
    raw = pd.read_csv(root/"physical_leads.csv.gz",usecols=[*KEY,*cols,"experiment","side"])
    references = pd.read_csv(root/"references.csv.gz",usecols=[*KEY,*cols])
    q = regime(raw[raw.checkpoint.eq(STAGE) & raw.arm.isin(MODELS)].groupby(
        [*KEY,"arm","seed","experiment","side"])[["mse","energy","dot"]].mean().reset_index())
    b = references[references.arm.isin(("native","strict_history","frozen_point"))].groupby(
        [*KEY,"seed","arm"]).mse.mean().unstack("arm").reset_index()
    data = []
    for tag,a,c,_ in PHYSICAL:
        p = q[q.experiment.eq(tag) & q.rayleigh.isin((a,c))]
        cover = (p.rayleigh.eq(a) & p.side.eq("A")) | (p.rayleigh.eq(c) & p.side.eq("B"))
        data.append(p.assign(near=cover))
    p = q[q.experiment.eq("activity") & q.panel.eq("activity") & q.stratum.isin(("stable","transition"))]
    near = (p.stratum.eq("transition") & p.side.eq("high")) | (p.stratum.eq("stable") & p.side.eq("low"))
    data.append(p.assign(near=near))
    values = pd.concat(data,ignore_index=True)
    keys = [*KEY,"experiment","arm","seed"]
    merged = values[values.near].merge(values[~values.near],on=keys,validate="one_to_one",
                 suffixes=("_near","_away")).merge(b,on=[*KEY,"seed"],validate="many_to_one")
    assert len(merged)*2==len(values)
    m = merged.assign(native_wins=lambda x:x.native<x.strict_history,
          net=lambda x:x.mse_away-x.mse_near,
          alignment_delta=lambda x:2*(x.dot_near-x.dot_away),
          power_delta=lambda x:x.energy_away-x.energy_near)
    np.testing.assert_allclose(m.net,m.alignment_delta+m.power_delta,rtol=3e-4,atol=2e-7)
    lo = m.frozen_point.clip(lower=1e-15)
    for name in ("net","alignment_delta","power_delta"):
        m[f"{name}_ridge_pct"] = 100*m[name]/lo
    m["bounded_direction_gap_ridge_pct"] = 100*((m.dot_near.clip(lower=0)**2/m.energy_near.clip(lower=1e-20))-
                                      (m.dot_away.clip(lower=0)**2/m.energy_away.clip(lower=1e-20)))/lo
    return m


def run(paths,out):
    out.mkdir(exist_ok=True)
    a = pd.concat([per_window(p) for p in paths],ignore_index=True)
    a.to_csv(out/"actions.csv.gz",index=False,compression=GZIP)
    vals = ["net","alignment_delta","power_delta","frozen_point","net_ridge_pct","alignment_delta_ridge_pct",
            "power_delta_ridge_pct","bounded_direction_gap_ridge_pct"]
    observation = a.copy()
    pairs = a[a.experiment.ne("activity")].assign(experiment="thermal_pooled")
    style = pd.concat((observation,pairs),ignore_index=True)
    groups = ["experiment","domain","panel","arm","file"]
    ans = style.groupby(groups)[vals].mean().groupby(level=groups[:-1]).mean()
    ans.to_csv(out/"action_summary.csv")
    b = style.groupby(["experiment","domain","panel","arm","file"]).native_wins.nunique()
    reversible = set(b[b.gt(1)].index)
    select = [tuple(v) in reversible for v in style[groups].itertuples(index=False,name=None)]
    q = style.loc[select]
    keys = ["experiment","domain","panel","arm","native_wins","file"]
    result = q.groupby(keys)[vals].mean().groupby(level=keys[:-1]).mean()
    result.to_csv(out/"within_file_native_competition.csv")
    save(out,code=digest(Path(__file__)),fits={p.name:digest(p/"receipt.json") for p in paths},
         retrospective_native_label=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    opt = argparse.ArgumentParser(description=__doc__)
    opt.add_argument("fits",nargs="*",type=Path,default=[HERE/"fits_42"])
    opt.add_argument("--output",type=Path,default=HERE/"action_audit")
    a = opt.parse_args()
    run(a.fits,a.output)
