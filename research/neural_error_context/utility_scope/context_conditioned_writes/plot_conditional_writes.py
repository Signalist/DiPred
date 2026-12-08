"""Render all 20 real physical leads for the two existing measured panels."""

from pathlib import Path
import sys

import pandas as pd

from fit_phase import save
from kinematics_data import digest
from score_blend import read
from score_conditional_writes import HERE, conditional
from score_mixed_piv import NATIVE_SOURCE, OLDER, PIV

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

OUT=HERE/"figures"
SEEDS=(42,7,109)
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","full_one_native":"Shared mixed state",
        "local_additive":"Additive write context","local_product":"Multiplicative write context",
        "measured_mean":"Measured mean","expanded_motion":"Measured-trained motion"}


def panel_curves(raw,panel,labels):
    slots=[]
    for rate,g in raw.groupby("rate"):
        case=g.groupby(["lead","arm","file","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
        values=case.groupby(level=[0,1]).mean().unstack("arm")
        assert set(values)==set(labels)
        render(values,labels,OUT/f"{panel}_rate{rate}")
        a=values.reset_index().melt(id_vars="lead",value_name="mse")
        b=(100*(1-values.div(values.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
        slots.append(a.merge(b,on=["arm","lead"],validate="one_to_one").assign(panel=panel,rate=rate))
    return slots


def run():
    OUT.mkdir(exist_ok=True)
    old=pd.concat([read(OLDER/str(s),"physical_leads.csv.gz") for s in SEEDS],ignore_index=True)
    charts, receipts=[],{}
    for panel in PIV:
        a,prior,fixed=conditional(panel,SEEDS)
        current=a[a.checkpoint.eq(1440) & a.arm.isin(LABELS)]
        ref=old[old.scope.eq(panel) & old.checkpoint.eq(480) & old.arm.eq("expanded_motion")]
        charts.extend(panel_curves(pd.concat((current,ref),ignore_index=True),panel,LABELS))
        receipts[panel]=dict(ours=prior,reference=fixed)
    a,prior,fixed=conditional("source_released",SEEDS)
    panel="numerical_cylinder"
    labels={"native":"Native DiPred","simple":"SimpleRes","full_one_native":"Shared mixed state",
            "local_additive":"Additive write context","numeric_one_native":"Numeric-only state",
            "local_product":"Multiplicative write context"}
    current=a[a.checkpoint.eq(1440)&a.panel.eq(panel)&a.arm.isin(labels)]
    old_n=pd.concat([read(NATIVE_SOURCE/str(j),"physical_leads.csv.gz") for j in range(4)],ignore_index=True)
    old_n=old_n[old_n.checkpoint.eq(480)&old_n.arm.isin(("native","simple"))&old_n.input_sha256.isin(current.input_sha256)]
    assert old_n.groupby("arm").size().eq(current.input_sha256.nunique()*20).all()
    charts.extend(panel_curves(pd.concat((current,old_n),ignore_index=True),panel,labels))
    receipts[panel]=dict(ours=prior,reference=fixed,
                         native=[digest(NATIVE_SOURCE/str(j)/"receipt.json") for j in range(4)])
    pd.concat(charts,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    save(OUT,code=digest(Path(__file__)),seed=list(SEEDS),matched=receipts,figure_dimensions=[1500,600],
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
