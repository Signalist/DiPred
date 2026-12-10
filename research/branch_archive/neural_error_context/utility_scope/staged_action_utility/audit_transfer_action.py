"""Separate over-energy and wrong action directions on already scored geometries."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from kinematics_data import digest

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"staged_native_phase"/"opened_geometries"
OUT = HERE/"transfer_action"


def run():
    OUT.mkdir(exist_ok=True)
    name="physical_leads.csv.gz"
    trusted(PREVIOUS,name)
    raw=pd.read_csv(PREVIOUS/name,low_memory=False)
    sub=raw[raw.arm.isin(("causal_direct","ordered_lag1","early_axis_scalar"))]
    keys=["domain","file","rate","origin","input_sha256","seed","arm"]
    lead=sub.groupby(keys).lead.agg(["size","nunique"])
    assert lead.eq(20).all().all()
    assert sub.groupby(keys)[["energy","dot"]].nunique().eq(1).all().all()
    x=sub.groupby(keys)[["mse","energy","dot"]].mean().reset_index()
    ref=x[x.arm.eq("early_axis_scalar")].drop(columns=["arm","energy","dot"]).rename(columns={"mse":"base"})
    v=x[x.arm.ne("early_axis_scalar")].merge(ref,on=keys[:-1],validate="many_to_one")
    np.testing.assert_allclose(v.mse,v.base-2*v["dot"]+v.energy,atol=2e-8,rtol=3e-6)
    denom=v.energy.clip(lower=1e-22)
    coef=(v["dot"]/denom).clip(lower=0,upper=1)
    v=v.assign(oracle_coefficient=coef,bounded_gain=2*coef*v["dot"]-coef*coef*v.energy,
               original_gain=2*v["dot"]-v.energy,wrong_orientation=v["dot"].le(0),loses_mse=v.mse.gt(v.base),
               overspent=(v["dot"].gt(0)&(2*v["dot"]<v.energy)))
    v.to_csv(OUT/"window_terms.csv.gz",index=False,compression=GZIP)
    cols=["base","dot","energy","bounded_gain","original_gain","wrong_orientation","loses_mse","overspent"]
    by_file=v.groupby(["domain","arm","file"])[cols].mean()
    by_file.to_csv(OUT/"originals.csv")
    summary=by_file.groupby(level=["domain","arm"]).mean()
    for key in ("dot","energy","bounded_gain","original_gain"):
        summary[f"{key}_pct_of_base"] = 100*summary[key]/summary.base
    summary.reset_index().to_csv(OUT/"summary.csv",index=False)
    # The best single scale per geometry uses target values here. Keep it
    # separate from the row-wise bound and from all source-fitted scores.
    alpha=(summary["dot"]/summary.energy).clip(0,1)
    physical_g=(2*alpha*summary["dot"]-alpha*alpha*summary.energy)/summary.base
    pd.DataFrame(dict(offline_one_scale=alpha,offline_one_scale_gain=100*physical_g)).to_csv(OUT/"geometry_oracle.csv")
    save(OUT,code=digest(Path(__file__)),previous=digest(PREVIOUS/"receipt.json"),offline_truth_bounds_only=True,
         updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(summary.xs("ordered_lag1",level="arm")[
          ["dot_pct_of_base","energy_pct_of_base","original_gain_pct_of_base","bounded_gain_pct_of_base","wrong_orientation","overspent"]]
          .round(4).to_string())


if __name__=="__main__":
    run()
