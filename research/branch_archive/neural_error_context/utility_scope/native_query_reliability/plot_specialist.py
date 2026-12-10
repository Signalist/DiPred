"""Plot the practical fixed-half control against both measured competitors."""

from pathlib import Path
import sys

import pandas as pd

from fit_phase import save
from fit_query_gate import HERE
from kinematics_data import digest
from score_blend import read
from score_mixed_piv import PIV,raw_view

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

FROM=HERE/"specialist_envelope"
POITIERS=HERE/"specialist_poitiers"
OUT=HERE/"figures"/"fixed_half"
OLDER=HERE.parent/"material_innovation"/"vorticity_balance"/"measured_source_transfer"/"poitiers_replay"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","motion_specialist":"Measured motion head",
        "native_additive":"Native additive head","fixed_half":"Fixed half blend","ordinary_ridge":"Ordinary ridge"}
SEEDS=(42,7,109)


def field_curves(x,label,rate):
    a=x[x.arm.isin(LABELS)]
    cases=a.groupby(["file","arm","lead","seed"]).mse.mean().groupby(level=[0,1,2]).mean()
    risk=cases.groupby(level=[1,2]).mean().unstack("arm")
    assert "native" in risk and "fixed_half" in risk and list(risk.index)==list(range(1,21))
    render(risk,{k:LABELS[k] for k in risk},OUT/f"{label}_rate{rate}")
    c=risk.reset_index().melt(id_vars="lead",value_name="mse_m2_s2")
    u=(100*(1-risk.div(risk.native,axis=0))).reset_index().melt(id_vars="lead",value_name="reduction_against_native_pct")
    return c.merge(u,on=["lead","arm"],validate="one_to_one").assign(panel=label,rate=rate)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    specialist=read(FROM,"physical_leads.csv.gz")
    series=[]
    for scope in PIV:
        source,locked=raw_view(scope,SEEDS,("full",))
        base=source[source.checkpoint.eq(1440)&source.arm.isin(("native","simple_refit"))]
        known=specialist[specialist.scope.eq(scope)]
        together=pd.concat((known,base),ignore_index=True)
        for rate,q in together.groupby("rate"):
            series.append(field_curves(q,scope,rate))
    p=read(POITIERS,"physical_leads.csv.gz")
    before=pd.read_csv(OLDER/"physical_leads.csv.gz")
    control=before[before.arm.isin(("native","ordinary_ridge","simple_refit"))]
    series.append(field_curves(pd.concat((p,control),ignore_index=True),"poitiers",2))
    pd.concat(series,ignore_index=True).to_csv(OUT/"physical_curves.csv",index=False)
    save(OUT,code=digest(Path(__file__)),measurements=digest(FROM/"receipt.json"),
         poitiers=digest(POITIERS/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
