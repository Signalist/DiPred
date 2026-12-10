"""Cross the Native and history queries with the most promising motion state."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from cylinder_data import BASE, HERE, HISTORY, ID, read
from fit_cylinder_state import OUT, SNAPSHOTS, normalization, predict, restore, schedule, train_model, verify_clock
from fit_material import set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION, SEEDS, transformed
from physical_metrics import rows

RESULTS = HERE/"motion_query"
CANDIDATES = {"motion_history_query":"motion_support","motion_zero_native":"history_only"}
POINTS = ("motion_support","motion_only","spatial_midpoint","spatial_history","history_only","motion_parallel",
          "native_k4","native","simple_refit")


def legal_bank(bank, index, variant):
    if variant=="motion_history_query":
        return dict(bank,native=bank["history_endpoint"])
    minimal = {k:v for k,v in bank.items() if k in ("x","hindcast",HISTORY,"history_endpoint","y")}
    return transformed(minimal,index,"motion_parallel",{})


def report(table):
    raw = table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),
                       late5=table.mse.where(table.lead.ge(16)))
    metrics=("mse","first","early5","late5","dynamic","lag1","lag4")
    key = ["panel","rate","checkpoint","role","domain","file","arm","seed"]
    p=raw.groupby(key)[list(metrics)].mean().reset_index()
    p.to_csv(RESULTS/"files_by_seed.csv",index=False)
    clock=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))]
    common=clock.groupby(key).mse.mean().reset_index()
    ans=[]
    for f,scope,cols in ((p,"whole",metrics),(common,"common_clock",("mse",))):
        pooled=f.groupby(key[:-1])[list(cols)].mean().reset_index()
        for (panel,rate,step),g in pooled.groupby(key[:3]):
            for arm in ("motion_support",*CANDIDATES,"motion_only"):
                for ref in sorted(set(g.arm)-{arm}):
                    sub=g[g.arm.isin((arm,ref))]
                    for m in cols:
                        stats=paired(sub,m,"arm",arm,ref)
                        absolute=sub.groupby("arm")[m].mean()
                        ans.append(dict(panel=panel,rate=rate,checkpoint=step,scope=scope,arm=arm,reference=ref,
                                        metric=m,absolute=absolute[arm],ref_absolute=absolute[ref],**stats))
    pd.DataFrame(ans).to_csv(RESULTS/"paired.csv",index=False)
    return len(clock)


def main():
    set_device()
    RESULTS.mkdir(exist_ok=True)
    panels=list(read())
    _,train,index=panels[0]
    _,fixed=normalization(train,index)
    claims={}
    for mode,model_arm in CANDIDATES.items():
        data=legal_bank(train,index,mode)
        claims[mode]={}
        for seed in SEEDS:
            folder=RESULTS/mode/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            draws=schedule(index,seed,SNAPSHOTS[-1])
            claims[mode][str(seed)]=train_model(data,index,model_arm,draws,seed,fixed,folder)
    prior=pd.read_csv(MOTION/"physical_leads.csv.gz")
    result=[prior[prior.arm.isin(POINTS)]]
    events=[]
    for panel,bank,index in panels[1:]:
        verify_clock(index,bank)
        for mode,arm in CANDIDATES.items():
            prepared=legal_bank(bank,index,mode)
            for seed in SEEDS:
                for checkpoint in SNAPSHOTS:
                    model=restore(arm,checkpoint,RESULTS/mode/str(seed),{"heads":{arm:claims[mode][str(seed)]}})
                    pred=predict(model,prepared,index,arm)
                    center=bank[HISTORY if mode=="motion_zero_native" else BASE]
                    for row in rows(index[list(ID)].to_dict("records"),mode,pred,bank["y"],center):
                        events.append(dict(row,checkpoint=checkpoint,seed=seed))
    result.append(pd.DataFrame(events))
    raw=pd.concat(result,ignore_index=True)
    assert not raw.duplicated([*ID,"lead","checkpoint","arm","seed"]).any()
    assert raw.groupby([*ID,"checkpoint","arm","seed"]).lead.nunique().eq(20).all()
    raw.to_csv(RESULTS/"physical_leads.csv.gz",index=False)
    common=report(raw)
    stamp=dict(code=digest(Path(__file__)),motion=digest(MOTION/"receipt.json"),seeds=list(SEEDS),models=claims,
               physical_leads=len(raw),common_leads=common,new_native_calls=0,independent_confirmation_opened=0)
    (RESULTS/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Matched motion-query arms scored on",len(raw),"physical lead records",flush=True)


if __name__=="__main__":
    main()
