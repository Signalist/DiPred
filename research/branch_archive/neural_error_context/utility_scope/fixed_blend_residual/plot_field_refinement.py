"""Render complete 20-point physical curves with all references paired by original."""

import sys
import pandas as pd

from calibration_data import SERIES
from fit_field_refinement import OUT as FIT
from fit_phase import save
from ridge_field_refinement import OUT as RIDGE
from score_blend import read
from score_mixed_piv import scope_folds
from stage_refinement_fields import HERE,filestamp

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

OUT=HERE/"figures"
SEEDS=(42,7,109)
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","motion_specialist":"Measured motion head",
        "ordinary_ridge":"Ordinary ridge","fixed_half":"Fixed half blend","direct":"Direct refinement",
        "outside":"Out-of-span refinement","span":"In-span reweighting","matched_ridge":"Matched ridge"}


def plot(raw,scene,rate):
    x=raw[raw.arm.isin(LABELS)]
    weights=x.groupby(["arm","file","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    curve=weights.groupby(level=[0,2]).mean().unstack(level=0)
    assert list(curve.index)==list(range(1,21)) and "native" in curve
    lab={k:LABELS[k] for k in curve}
    render(curve,lab,OUT/f"{scene}_rate{rate}")
    ref=(100*(1-curve.div(curve.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
    line=curve.reset_index().melt(id_vars="lead",value_name="mse_m2_s2")
    return line.merge(ref,on=["arm","lead"],validate="one_to_one").assign(panel=scene,rate=rate)


def run():
    OUT.mkdir(exist_ok=True)
    values=[]
    for scene in SERIES:
        refs=[]
        for seed in SEEDS:
            for j in scope_folds(scene):
                base=read(FIT/str(seed)/str(j)/scene,"physical_leads.csv.gz")
                refs.append(base[base.checkpoint.eq(144)])
                refs.append(read(RIDGE/str(seed)/str(j)/scene,"physical_leads.csv.gz"))
        raw=pd.concat(refs,ignore_index=True)
        for rate,r in raw.groupby("rate"):
            values.append(plot(r,scene,rate))
    x=read(HERE/"poitiers","physical_leads.csv.gz")
    values.append(plot(x,"poitiers",2))
    pd.concat(values,ignore_index=True).to_csv(OUT/"physical_curves.csv",index=False)
    save(OUT,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0,
         physical_dimensions=[1500,600],seeds=list(SEEDS))


if __name__=="__main__":
    run()
