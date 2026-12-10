"""Match the evidence supplied to confidence heads fitted on exposed motion windows."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from cf_archive import HERE, SEEDS, read_cache
from confidence_model import input_fields
from cylinder_data import BASE, ID
from fit_confidence import OUT as PRIOR, STEPS, legal, process, restore, tag, train
from fit_cylinder_state import normalization, schedule, verify_clock
from fit_material import METRICS, set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION
from physical_metrics import rows

OUT=HERE/"exposure"
MODES={"in_fit_delayed":"delayed","in_fit_observed":"observed","in_fit_motion":"motion"}
REFS=("in_fit","aligned","oof_clock","fit_clock","frozen_motion","spatial_midpoint")
KEYS=["panel","rate","checkpoint","role","domain","file","arm","seed"]


def report(raw):
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    a=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    individual=a.groupby(KEYS)[list(METRICS)].mean()
    individual.to_csv(OUT/"physical_files.csv")
    f=individual.groupby(level=KEYS[:-1]).mean().reset_index()
    same=raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0))|(raw.rate.eq(2)&raw.lead.le(10))]
    clock=same.groupby(KEYS).mse.mean().groupby(level=KEYS[:-1]).mean().reset_index()
    tests=[]
    for table,scope,metrics in ((f,"whole",("mse","first","early5","late5","dynamic","lag1","lag4")),
                                (clock,"common_clock",("mse",))):
        for (panel,rate,step),g in table.groupby(KEYS[:3]):
            for arm in ("in_fit",*MODES):
                for ref in sorted(set(g.arm)-{arm}):
                    sub=g[g.arm.isin((arm,ref))]
                    for m in metrics:
                        est=paired(sub,m,"arm",arm,ref)
                        values=sub.groupby("arm")[m].mean()
                        tests.append(dict(panel=panel,rate=rate,checkpoint=step,scope=scope,arm=arm,reference=ref,
                                          metric=m,absolute=values[arm],ref_absolute=values[ref],**est))
    pd.DataFrame(tests).to_csv(OUT/"paired.csv",index=False)
    return len(clock)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data=iter(read_cache())
    role,bank,ix,store=next(data)
    assert role=="fit"
    _,norm=normalization(bank,ix)
    y,center=bank["y"],bank[BASE]
    factor={int(r):v for r,v in json.loads((MOTION/"receipt.json").read_text())["input_scale"].items()}
    upstream=json.loads((PRIOR/"receipt.json").read_text())
    recorded={}
    for seed in SEEDS:
        root=OUT/str(seed)
        root.mkdir(exist_ok=True)
        order=schedule(ix,seed,STEPS[-1])
        signature=hashlib.sha256(np.stack(order).tobytes()).hexdigest()
        assert signature==upstream["models"][str(seed)]["draws"]
        d=store[tag("support",seed,False)]
        obs=legal(bank)
        heads={}
        for mode,feat in MODES.items():
            x=input_fields(obs,d,ix,feat,factor)
            heads[mode]=train(x,d,center,y,order,seed,norm,mode,root)
            assert heads[mode]["parameters"]==upstream["models"][str(seed)]["heads"]["in_fit"]["parameters"]
        recorded[str(seed)]=dict(heads=heads,order=signature)
    previous=pd.read_csv(PRIOR/"physical_leads.csv.gz")
    previous=previous[previous.arm.isin(REFS)]
    fresh=[]
    for role,bank,index,deltas in data:
        verify_clock(index,bank)
        c,y=bank[BASE],bank["y"]
        meta=index[list(ID)].to_dict("records")
        obs=legal(bank)
        for seed in SEEDS:
            d=deltas[tag("support",seed,False)]
            root=OUT/str(seed)
            for mode,feat in MODES.items():
                x=input_fields(obs,d,index,feat,factor)
                for step in STEPS:
                    m=restore(root,mode,step,recorded[str(seed)]["heads"][mode])
                    p,_=process(m,x,c,d)
                    fresh.extend(dict(r,seed=seed,checkpoint=step) for r in rows(meta,mode,p,y,c))
    result=pd.concat([previous,pd.DataFrame(fresh)],ignore_index=True)
    key=[*ID,"seed","arm","checkpoint"]
    assert not result.duplicated([*key,"lead"]).any()
    assert result.groupby(key).lead.nunique().eq(20).all()
    clock=report(result)
    note=dict(code=digest(Path(__file__)),confidence=digest(PRIOR/"receipt.json"),retrained=recorded,
              physical_leads=len(result),clock_file_method_rows=clock,native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(note,indent=2)+"\n")
    print("Verified matched exposure controls on",len(result),"physical lead predictions",flush=True)


if __name__=="__main__":
    main()
