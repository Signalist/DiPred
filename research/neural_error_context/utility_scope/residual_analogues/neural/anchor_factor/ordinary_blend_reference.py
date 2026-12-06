"""Compare genuinely matched two-member ensembles before introducing another learned gate."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from fit_anchor_factor import HERE, KEY, OUT, SEEDS, design, issue, registry
from fit_material import banks, set_device
from kinematics_data import digest
from neural_frozen_archive import require
from physical_metrics import rows
from residual_neural import assemble

CENTER="history_base_history"
CHOICES=("history_base_parallel","history_base_native","history_base_displaced","issued_base_history","issued_base_native")
METRICS=("mse","dynamic","lag1","lag4","first","early5","late5")


def stack(f,arm):
    return torch.stack([f[f"{arm}__{s}"] for s in SEEDS])


def calibrate(pred,meta,truth):
    base=stack(pred,CENTER)
    residual=truth[None]-base
    tables=[]
    for k in CHOICES:
        d=stack(pred,k)-base
        axes=(0,2,3,4,5)
        energy=d.square().mean(axes).cpu().numpy()
        dot=(d*residual).mean(axes).cpu().numpy()
        temp=meta[list(KEY)].assign(energy=energy,dot=dot)
        t=temp.groupby(["rate","file"])[["energy","dot"]].mean().groupby(level="rate").mean()
        t["right_weight"]=(t["dot"]/t.energy.clip(lower=1e-12)).clip(lower=0,upper=1)
        tables.append(t.reset_index().assign(right=k))
    return pd.concat(tables,ignore_index=True)


def scores(meta,y,f,weights):
    result=[]
    index=meta[list(KEY)].to_dict("records")
    for seed in SEEDS:
        center=f[f"{CENTER}__{seed}"]
        result.extend(dict(q,seed=seed) for q in rows(index,CENTER,center,y,center))
        for k in CHOICES:
            companion=f[f"{k}__{seed}"]
            a=meta.rate.map(weights[weights.right.eq(k)].set_index("rate").right_weight)
            co=torch.as_tensor(a.to_numpy(),dtype=center.dtype,device=center.device)[:,None,None,None,None]
            for suffix,p in (("_endpoint",companion),("_midpoint",center+.5*(companion-center)),
                             ("_validation_fit",center+co*(companion-center))):
                result.extend(dict(q,seed=seed) for q in rows(index,k+suffix,p,y,center))
    return pd.DataFrame(result)


def main():
    set_device()
    base=json.loads((OUT/"receipt.json").read_text())
    data,index,_=banks()
    _,(v,i)=assemble(data,index)
    hit=i.domain.eq("numerical_controlled_cylinder").to_numpy()
    v={k:u[hit] for k,u in v.items()}
    i=i[hit].reset_index(drop=True)
    valid=issue(v,design(v),base["training"],base["source_issued_head_weights"])
    fitted=calibrate(valid,i,v["y"])
    fitted.to_csv(OUT/"ordinary_blend_validation_weights.csv",index=False)
    pack,meta,old,target,tag=registry()
    assert set(i.file).isdisjoint(set(meta.file))
    pred=issue(pack,design(pack),base["training"],base["source_issued_head_weights"],old)
    y=torch.load(require(target,tag),map_location="cpu",weights_only=False)
    assert all(meta[k].tolist()==[v[k] for v in y["rows"]] for k in KEY)
    raw=scores(meta,y["y"].cuda(),pred,fitted)
    q=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                 late5=raw.mse.where(raw.lead.ge(16)))
    assert len(q)==36*20*len(SEEDS)*(1+3*len(CHOICES))
    assert not q.duplicated([*KEY,"lead","arm","seed"]).any()
    q.to_csv(OUT/"ordinary_blend_leads.csv.gz",index=False)
    keys=["role","domain","file","rate","arm"]
    files=q.groupby([*keys,"seed"])[list(METRICS)].mean().groupby(level=keys).mean().reset_index()
    best="issued_base_native_midpoint"
    comps=[]
    for rate,g in files.groupby("rate"):
        for arm,refs in [(best,[k for k in g.arm.unique() if k!=best])]+[
                          (k+"_validation_fit",[k+"_midpoint",CENTER]) for k in CHOICES]:
            for ref in refs:
                a=g[g.arm.isin((arm,ref))]
                for metric in METRICS:
                    q=paired(a,metric,"arm",arm,ref)
                    risk=a.groupby("arm")[metric].mean()
                    comps.append(dict(rate=rate,arm=arm,reference=ref,metric=metric,
                                      candidate_mean=risk[arm],reference_mean=risk[ref],**q))
    pd.DataFrame(comps).to_csv(OUT/"ordinary_blend_paired.csv",index=False)
    sign=dict(code=digest(Path(__file__)),anchor_receipt=digest(OUT/"receipt.json"),calibration_original_files=i.file.nunique(),
              replay_original_files=meta.file.nunique(),lead_rows=len(raw),new_native_calls=0,
              constant_fitted_from_validation_only=True, confirmation_opened=0)
    (OUT/"ordinary_blend_receipt.json").write_text(json.dumps(sign,indent=2)+"\n")
    print("Scored",len(raw),"true lead records for the equal-member prediction combination controls.")


if __name__=="__main__":
    main()
