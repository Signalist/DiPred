"""Repeat the balanced objective across fixed seeds without reopening any confirmation set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from balance_leads import continue_fit, risks
from fit_material import banks, set_device
from kinematics_data import digest
from residual_neural import (ARMS, HERE, STRONG, assemble, batches, context, evaluate,
                             frame_context, train)

SEEDS=(42,7,109)
OUT=HERE/"replication"


def combined(output, data):
    a = pd.concat(data,ignore_index=True)
    a=a[a.domain.eq("numerical_controlled_cylinder")].copy()
    a["first"]=a.mse.where(a.lead.eq(1))
    a["early5"]=a.mse.where(a.lead.le(5))
    a["late5"]=a.mse.where(a.lead.ge(16))
    keys=["seed","role","domain","file","rate","arm"]
    metrics=["mse","dynamic","mean_field","lag1","lag4","first","early5","late5"]
    per=a.groupby(keys)[metrics].mean().reset_index()
    assert per.groupby(["role","domain","file","rate","arm"]).seed.nunique().eq(3).all()
    per.to_csv(output/"controlled_seed_file.csv",index=False)
    agg=per.groupby(keys[1:])[metrics].mean().reset_index()
    agg.to_csv(output/"controlled_seed_mean.csv",index=False)
    paired_rows=[]
    scopes=[("mean",agg)]+[(s,g) for s,g in per.groupby("seed")]
    for seed,table in scopes:
        for rate,g in table.groupby("rate"):
            for ref in (STRONG,"native_parallel","history_recurrent","displaced_recurrent",
                        "simple_refit","native","ordinary_logit","strong_state_history"):
                for m in metrics:
                    est=paired(g[g.arm.isin(("native_recurrent",ref))],m,"arm","native_recurrent",ref)
                    paired_rows.append(dict(rate=rate,seed=seed,reference=ref,metric=m,**est))
    pd.DataFrame(paired_rows).to_csv(output/"controlled_paired.csv",index=False)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    d,index,source=banks()
    (f,fi),(h,hi)=assemble(d,index)
    ss=context(f)
    st=context(h)
    ff={k:frame_context(f,k,ss) for k in ARMS}
    hh={k:frame_context(h,k,st) for k in ARMS}
    risk=risks(f[STRONG],f["y"],fi)
    w=risk.clip(lower=1e-9).pow(-.5)
    w=w.div(w.mean(1),axis=0)
    w=torch.tensor(w.reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    s=torch.tensor(risk.mean(1).reindex(fi.rate).to_numpy(),device="cuda",dtype=torch.float32)
    old=HERE/"lead_balance"/"balanced"/"physical_leads.csv.gz"
    r=[pd.read_csv(old,low_memory=False).assign(seed=42)]
    receipt={}
    for seed in SEEDS[1:]:
        folder=OUT/str(seed)
        folder.mkdir(exist_ok=True)
        anchor=folder/"start"
        anchor.mkdir(exist_ok=True)
        order=batches(fi,720,seed)
        ledger={}
        for arm in ARMS:
            plain=train(arm,ff[arm],fi,f["y"],f[STRONG],order[:360],(360,),seed,anchor)
            frozen=anchor/f"{arm}_360.pt"
            more=continue_fit(arm,ff[arm],f[STRONG],f["y"],fi,w,s,order[360:],frozen,folder)
            ledger[arm]={"first":plain,"continued":more}
        physical=evaluate(folder,ARMS,hi,h,hh,(720,))
        physical.to_csv(folder/"physical_leads.csv.gz",index=False)
        r.append(physical.assign(seed=seed))
        receipt[str(seed)]=dict(weights=ledger,physical_rows=len(physical))
        (folder/"receipt.json").write_text(json.dumps(receipt[str(seed)],indent=2)+"\n")
    combined(OUT,r)
    payload=dict(code=digest(Path(__file__)),sources=source,seeds=list(SEEDS),baseline_seed42=digest(old),
                 frozen_center=STRONG,repeated=receipt,held_original_controls=6,confirmation_opened=0,
                 score_rows=sum(map(len,r)),native_calls=0,seeds_not_independent_observations=True)
    (OUT/"receipt.json").write_text(json.dumps(payload,indent=2)+"\n")
    print("Recorded",payload["score_rows"],"balanced-objective lead records across the three fixed seeds.")


if __name__=="__main__":
    main()
