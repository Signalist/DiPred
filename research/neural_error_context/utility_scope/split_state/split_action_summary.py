"""Cross-check signed state actions, mean/dynamic gains and model activity."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save
from fit_split_state import HERE, OUT as FIT, SEEDS
from kinematics_data import digest
from score_blend import read
from score_split_state import OUT as SCORE, SCOPES

OUT=HERE/"action_summary"
TERMS=["along_energy","outside_energy","along_gain","outside_gain","net_gain","base_mse","mean_gain","dynamic_gain"]


def save_scope(scope):
    roots=[]
    for seed in SEEDS:
        for tag in range(4) if scope.startswith("source") else ("deployment",):
            roots.append(FIT/str(seed)/str(tag)/scope)
    rows=pd.concat([read(p,"actions.csv.gz") for p in roots],ignore_index=True)
    raw=np.asarray(rows[TERMS],dtype=float)
    assert np.isfinite(raw).all()
    np.testing.assert_allclose(rows.along_gain+rows.outside_gain,rows.net_gain,rtol=4e-4,atol=8e-8)
    np.testing.assert_allclose(rows.mean_gain+rows.dynamic_gain,rows.net_gain,rtol=4e-4,atol=8e-8)
    keys=["domain","panel","arm","checkpoint","seed","file","rate"]
    rates=rows.groupby(keys)[TERMS].mean().reset_index()
    f=rates.groupby(keys[:-1])[TERMS].mean().reset_index()
    means=f.groupby([*keys[:4],"file"])[TERMS].mean()
    a=means.groupby(level=[0,1,2,3]).mean()
    b=a[["along_gain","outside_gain","net_gain","mean_gain","dynamic_gain"]].div(a.base_mse,axis=0)*100
    b.columns=[c+"_pct_of_base" for c in b]
    whole=read(SCORE/scope,"absolute.csv").query('checkpoint==480 and rate=="pooled" and seed=="mean_seed"')
    activity=whole[["domain","panel","arm","checkpoint","fluctuation","fluct_corr","target_fluctuation"]]
    result=pd.concat((a,b),axis=1).reset_index().merge(activity,on=keys[:4],how="left",validate="one_to_one")
    p=OUT/scope
    p.mkdir(parents=True,exist_ok=True)
    f.to_csv(p/"files.csv.gz",index=False,compression=GZIP)
    result.to_csv(p/"summary.csv",index=False)
    save(p,scope=scope,code=digest(Path(__file__)),primary=digest(SCORE/scope/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(result.query('checkpoint==480 and arm in ["one_native","four_native"]')[
        ["domain","panel","arm","net_gain_pct_of_base","mean_gain_pct_of_base","dynamic_gain_pct_of_base"]].round(4).to_string(index=False))


if __name__=="__main__":
    for x in SCOPES:
        save_scope(x)
