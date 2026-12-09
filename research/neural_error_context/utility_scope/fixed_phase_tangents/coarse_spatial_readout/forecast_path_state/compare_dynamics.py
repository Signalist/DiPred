"""Record physical dynamics summaries from committed lead rows, equal by original file."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import save, trusted
from score_innovation_assay import files
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
CREDIT=HERE.parent/"first_lead_credit"/"results"
ACCESS=HERE.parent/"native_reference_access"/"results"
PATH=HERE/"results"
METRICS=("mse","first","early5","late5","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr",
         "energy","alignment","utility")


def numerical(role,root):
    trusted(root,"leads.csv.gz")
    values=pd.read_csv(root/"leads.csv.gz")
    vals=values[values.checkpoint.eq(384)].copy()
    vals=vals.assign(first=vals.mse.where(vals.lead.eq(1)), early5=vals.mse.where(vals.lead.le(5)),
                     late5=vals.mse.where(vals.lead.ge(16)))
    rows=[]
    cols=[x for x in METRICS if x in vals]
    for clock,d in (("full",vals),*((f"rate{k}",v) for k,v in vals.groupby("rate"))):
        f=files(d,["arm"],cols)
        means=f.groupby(level="arm").mean().reset_index()
        means["files"]=f.groupby(level="arm").size().to_numpy()
        for x in means.arm.tolist():
            assert means.loc[means.arm.eq(x),"files"].item()==vals.file.nunique()
        rows.append(means.assign(experiment=role,clock=clock))
    return pd.concat(rows,ignore_index=True)


def run():
    ready={"first_lead_credit":CREDIT/"first_weighted"/"replication",
           "parallel_control":CREDIT/"parallel"/"replication",
           "older_credit":CREDIT/"old_transfer",
           "native_attribution":ACCESS/"replication",
           "older_native":ACCESS/"old_transfer",
           "forecast_path":PATH}
    merged=pd.concat([numerical(x,p) for x,p in ready.items()],ignore_index=True)
    assert np.isfinite(merged.mse).all()
    out=PATH/"physical_summaries"
    out.mkdir(exist_ok=True)
    merged.to_csv(out/"metrics.csv",index=False)
    save(out,code=filestamp(__file__),previous={k:filestamp(v/"receipt.json") for k,v in ready.items()},
         new_confirmation_opened=0,new_native_denoises=0)
    print(merged.query('clock=="full" and experiment=="forecast_path"')[list(METRICS)+["arm"]].round(7).to_string(index=False))


if __name__=="__main__":
    run()
