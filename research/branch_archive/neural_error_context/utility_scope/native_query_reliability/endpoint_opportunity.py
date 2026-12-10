"""Measure the offline convex envelope between the two true endpoint models."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_additive_history_query import ALT,OUT as HISTORY,measured
from fit_additive_support import ARM
from fit_conditional_writes import OUT as NATIVE,predict
from fit_dynamic import setup
from fit_mixed_piv import subset
from fit_phase import GZIP,save,trusted
from fit_query_gate import HERE
from fit_split_state import prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from score_blend import read
from split_state_data import assemble

OUT=HERE/"endpoint_opportunity"
SEED=42


@torch.inference_mode()
def summarize(p,y,meta,fold,scope):
    n=NATIVE/str(SEED)/str(fold)/ARM/"step1440.pt"
    h=HISTORY/str(fold)/ALT/"step1440.pt"
    y=y.cuda()
    pn,_,_=predict(p,ARM,n)
    ph,_,_=predict(replace(p,native=p.history),ARM,h)
    reduce=(1,2,3,4)
    residual=pn-y
    direction=ph-pn
    nn=residual.square().mean(reduce)
    hh=(ph-y).square().mean(reduce)
    beta=(residual*direction).mean(reduce)
    power=direction.square().mean(reduce)
    oracle=(-beta / power.clamp_min(1e-20)).clamp(0.,1.)
    risk=nn+2*oracle*beta+oracle.square()*power
    half=nn+beta+.25*power
    exact=(residual+oracle[:,None,None,None,None]*direction).square().mean(reduce)
    torch.testing.assert_close(risk,exact,atol=5e-9,rtol=2e-6)
    cols=["input_sha256","domain","panel","file","origin","rate"]
    metrics=(nn,hh,half,risk,oracle,beta,power)
    label=("native_query_mse","history_query_mse","half_field_mse","oracle_field_mse",
           "oracle_history_weight","error_difference_inner_product","query_prediction_difference_energy")
    table=meta[cols].assign(scope=scope,fold=fold,**{k:v.cpu().numpy() for k,v in zip(label,metrics)})
    ref=read(HISTORY/str(fold)/scope,"physical_leads.csv.gz")
    present=ref[ref.checkpoint.eq(1440)&ref.arm.isin((ARM,ALT))]
    a=present.groupby(["input_sha256","arm"]).mse.mean().unstack()
    b=table.set_index("input_sha256")
    assert set(a.index)==set(b.index)
    np.testing.assert_allclose(a[ARM],b.loc[a.index,"native_query_mse"],rtol=3e-6,atol=2e-9)
    np.testing.assert_allclose(a[ALT],b.loc[a.index,"history_query_mse"],rtol=3e-6,atol=2e-9)
    return table


def run():
    setup()
    r,raw,stamp=data("source")
    note=trusted(BRIDGE,"roster.csv.gz")
    cache=CACHE/note["cache"]
    assert digest(cache)==note["cache_sha256"]
    archive=torch.load(cache,map_location="cpu",weights_only=True)
    parts=[]
    for fold in range(4):
        _,_,_,_,_,views,_=prepare(r,raw,stamp,fold)
        for scope,meta,y,anc,ids,_ in views:
            if scope=="source_released":
                p,_=assemble(meta,y,anc,ids,stamp,fold,scope)
                parts.append(summarize(p,y["y"][ids],meta.iloc[ids],fold,scope))
        m,p,y,_,_=loaded_bridge(fold)
        enriched,_=measured(p,archive,fold,r)
        label="measured_expanded" if fold==3 else "measured_original"
        j=np.flatnonzero(m.panel.eq(label)&m.group.isin(SPLITS[fold]))
        parts.append(summarize(subset(enriched,j),y[j],m.iloc[j],fold,label))
    raw=pd.concat(parts,ignore_index=True)
    keys=["scope","domain","panel","file"]
    variables=[k for k in raw if "_mse" in k]
    agg=raw.groupby(keys)[variables].mean().groupby(level=[0,1,2]).mean().reset_index()
    for x in ("half","oracle"):
        best=np.minimum(agg.native_query_mse,agg.history_query_mse)
        agg[x+"_vs_best_fixed_pct"]=100*(1-agg[f"{x}_field_mse"]/best)
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"matched_fields.csv.gz",index=False,compression=GZIP)
    agg.to_csv(OUT/"physical_risk.csv",index=False)
    save(OUT,code=digest(Path(__file__)),scope="offline_oracle_output_convex_hull",source=stamp,
         weights_seed=SEED,new_native_denoises=0,new_confirmation_opened=0)
    print(agg.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
