"""Render measured original and numerical per-original 20-frame risks."""

import argparse
from pathlib import Path
import sys

import pandas as pd

from fit_phase import save
from fit_query_gate import HERE
from kinematics_data import digest
from score_blend import read
from score_mixed_piv import NATIVE_SOURCE,OLDER,PIV
from score_query_gate import cohort

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

LABELS={"native":"Native DiPred","simple":"SimpleRes","simple_refit":"SimpleRes",
        "local_additive":"Fixed Native query","matched_history_query":"Fixed history query",
        "scalar_query":"Scalar query calibration","global_signed_query":"Pooled learned router",
        "local_signed_query":"Local signed router","local_unsigned_query":"Local unsigned router",
        "expanded_motion":"Measured-trained motion","half_query":"Fixed half query"}


def run(seeds,label):
    out=HERE/"figures"/label
    out.mkdir(exist_ok=True,parents=True)
    plots,links=[],{}
    charts=(*PIV,"source_released")
    for scope in charts:
        use,history,_,provenance=cohort(scope,seeds)
        if history is not None:
            use=pd.concat((use,history),ignore_index=True)
        use=use[use.checkpoint.eq(1440)&use.arm.isin(LABELS)]
        if scope in PIV:
            old=pd.concat([read(OLDER/str(j),"physical_leads.csv.gz") for j in seeds],ignore_index=True)
            old=old[old.scope.eq(scope)&old.checkpoint.eq(480)&old.arm.eq("expanded_motion")]
            plot=scope
        else:
            plot="numerical_cylinder"
            use=use[use.domain.eq(plot)]
            old=pd.concat([read(NATIVE_SOURCE/str(j),"physical_leads.csv.gz") for j in range(4)],ignore_index=True)
            old=old[old.checkpoint.eq(480)&old.input_sha256.isin(use.input_sha256)&old.arm.isin(("native","simple"))]
        both=pd.concat((use,old),ignore_index=True)
        links[plot]=provenance
        for rate,r in both.groupby("rate"):
            by=r.groupby(["arm","file","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
            v=by.groupby(level=[0,2]).mean().unstack("arm")
            assert list(v.index)==list(range(1,21)) and "native" in v
            render(v,{k:LABELS[k] for k in v},out/f"{plot}_rate{rate}")
            curve=v.reset_index().melt(id_vars="lead",value_name="mse")
            diff=(100*(1-v.div(v.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
            plots.append(curve.merge(diff,on=["lead","arm"],validate="one_to_one").assign(panel=plot,rate=rate))
    pd.concat(plots,ignore_index=True).to_csv(out/"physical_curves.csv",index=False)
    save(out,code=digest(Path(__file__)),matched=links,figure_dimensions=[1500,600],
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42])
    a.add_argument("--label",choices=("pilot","repeat"),default="pilot")
    x=a.parse_args()
    run(tuple(x.seeds),x.label)
