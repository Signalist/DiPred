"""Summarize reference effects and increment Native access at the original-file level."""

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alignment import render
from kinematics_data import digest
from run_factorial import EXPOSURE_CELLS,HERE,OUT,STEPS,ZERO
from run_innovations import FROZEN,KEYS,RUNS as PARENT_RUNS,read_json,write
from sampling_context.score_context import METRICS,boot,gain

RESULT = HERE/"results"
CELLS = ("oof_target_oof_features","full_target_oof_features",
         "oof_target_full_features","full_target_full_features")
EXPERIMENT_ARMS = ("current","history")
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","prior_final":"Prior strong neural",
          "frozen_calibrated":"Frozen calibrated motion","full_target_full_features":"Full target and conditions",
          "oof_target_oof_features":"Group-held target and conditions","full_target_oof_features":"Full target only",
          "oof_target_full_features":"Full conditioning only","history_proxy":"No explicit Native in the head",
          "zero_native_calibrated":"Calibrated history-only motion","strict_history":"Strict history-only result"}


def load(parent, records, cell, seed):
    items=[]
    for arm,sha in records.items():
        local=parent/arm
        detail=read_json(local/"receipt.json")
        assert digest(local/"receipt.json")==sha and detail["steps"]==600
        path=local/"physical_leads.csv.gz"
        assert digest(path)==detail["products"][path.name]
        items.append(pd.read_csv(path).assign(seed=seed,cell=cell))
    return items


def collect():
    series=[]
    for seed in (42,7,109):
        p=OUT/str(seed)
        r=read_json(p/"receipt.json")
        assert r["freeze"]==digest(p/"lock.json")
        for cell,records in r["arms"].items():
            series.extend(load(p/cell,records,cell,seed))
        parent_refs=None
        for cell,name in zip((CELLS[0],CELLS[3]),(str(seed),f"in_fit_{seed}")):
            root=PARENT_RUNS/name
            old=read_json(root/"receipt.json")
            series.extend(load(root,{k:old["arms"][k] for k in EXPERIMENT_ARMS},cell,seed))
            path=root/"references.csv.gz"
            if parent_refs is None:
                assert digest(path)==old["products"][path.name]
                parent_refs=pd.read_csv(path).assign(seed=seed,cell="baseline")
        assert digest(p/"controls.csv.gz")==r["controls"]
        controls=pd.read_csv(p/"controls.csv.gz").assign(cell="baseline")
        parent_refs=parent_refs.loc[~parent_refs.arm.isin(controls.arm.unique())]
        for step in STEPS:
            series.append(pd.concat([parent_refs,controls],ignore_index=True).assign(checkpoint=step))
    raw=pd.concat(series,ignore_index=True)
    fields=[*KEYS,"arm","cell","seed","checkpoint"]
    assert raw.groupby(fields).lead.nunique().eq(20).all()
    assert not raw.duplicated([*fields,"lead"]).any()
    return raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                      late5=raw.mse.where(raw.lead.ge(16)),utility=2*raw["dot"]-raw.energy)


def fixed_cells(z):
    parts=[]
    features=z[(z.cell.isin(CELLS))&z.arm.isin(EXPERIMENT_ARMS)]
    if not len(features):
        return parts
    for (panel,rate,step,arm),r in features.groupby(["panel","rate","checkpoint","arm"]):
        for seed in (0,42,7,109):
            cases=r if seed==0 else r.loc[r.seed.eq(seed)]
            for metric in ("mse","first","early5","late5","dynamic","mean_field","lag1","lag4"):
                if metric not in cases:
                    continue
                q=cases.groupby(["group","file","cell"])[metric].mean().unstack("cell")[list(CELLS)]
                operators = {
                    "target_full": lambda v: 100*(v[...,0]+v[...,2]-v[...,1]-v[...,3])/(2*v[...,0]),
                    "conditioning_full": lambda v: 100*(v[...,0]+v[...,1]-v[...,2]-v[...,3])/(2*v[...,0]),
                    "interaction": lambda v: 100*(v[...,1]+v[...,2]-v[...,0]-v[...,3])/v[...,0],
                    "both_full_vs_both_oof": lambda v:100*(1-v[...,3]/v[...,0]),
                }
                for rule,calc in operators.items():
                    result=boot(q,calc)
                    absolute={name:float(q[name].mean()) for name in CELLS}
                    result.pop("candidate_mse")
                    result.pop("reference_mse")
                    parts.append(dict(panel=panel,rate=rate,checkpoint=step,seed=seed,arm=arm,
                                      metric=metric,effect=rule,**absolute,**result))
    return parts


def controls(z,scope):
    parts=[]
    arms=z[z.arm.eq("history") & z.cell.isin((CELLS[3],"history_proxy","strict_history"))].copy()
    arms["comparison"]=arms.cell
    rest=z[z.cell.eq("baseline")].assign(comparison=z.loc[z.cell.eq("baseline"),"arm"])
    group=pd.concat([arms,rest],ignore_index=True)
    pairs=[(CELLS[3],r) for r in ("history_proxy","strict_history",FROZEN,ZERO,"prior_final","empirical","fforma6")]
    pairs+=[("history_proxy",r) for r in (FROZEN,"strict_history")]
    pairs+=[("strict_history",r) for r in (ZERO,FROZEN,"prior_final","empirical")]
    for (panel,rate,step),r in group.groupby(["panel","rate","checkpoint"]):
        for seed in (0,42,7,109):
            cases=r if seed==0 else r.loc[r.seed.eq(seed)]
            for m in ("mse",) if scope=="common_clock" else METRICS:
                q=cases.groupby(["group","file","comparison"])[m].mean().unstack("comparison")
                for a,b in pairs:
                    if a not in q or b not in q:
                        continue
                    x=q[[a,b]].dropna()
                    parts.append(dict(scope=scope,panel=panel,rate=rate,checkpoint=step,seed=seed,metric=m,
                                      candidate=a,reference=b,positive=int(x[a].lt(x[b]).sum()),**boot(x,gain)))
    return parts


def main():
    raw=collect()
    RESULT.mkdir(exist_ok=True)
    key = ["panel","group","file","rate","arm","cell","seed","checkpoint"]
    metrics = (*METRICS,"dot","energy","utility","fluctuation","fluct_corr")
    per_file=raw.groupby(key)[list(metrics)].mean().reset_index()
    per_file.to_csv(RESULT/"files.csv",index=False)
    fine=raw.rate.eq(1)&raw.lead.mod(2).eq(0)
    coarse=raw.rate.eq(2)&raw.lead.le(10)
    common=raw.loc[fine|coarse].copy()
    common["physical_lead"]=np.where(common.rate.eq(1),common.lead//2,common.lead)
    common.groupby(key+["physical_lead"]).mse.mean().reset_index().to_csv(RESULT/"common_clock.csv.gz",index=False,
                                                                          compression={"method":"gzip","mtime":0})
    complete=fixed_cells(per_file)
    matched=fixed_cells(common[key+["mse"]])
    pd.DataFrame([*(dict(scope="whole",**r) for r in complete),
                  *(dict(scope="common_clock",**r) for r in matched)]).to_csv(RESULT/"factorial.csv",index=False)
    pd.DataFrame([*controls(per_file,"whole"),*controls(common[key+["mse"]],"common_clock")]).to_csv(
        RESULT/"native_access.csv",index=False)
    k=["panel","file","rate","arm","cell","checkpoint","lead"]
    full=raw.groupby(k).mse.mean()
    curve=full.groupby(level=[i for i in k if i!="file"]).mean().reset_index()
    curve.to_csv(RESULT/"curves.csv",index=False)
    focus=curve[(curve.checkpoint.eq(STEPS[-1])) & (curve.arm.eq("history")|curve.cell.eq("baseline"))].copy()
    focus["method"]=np.where(focus.cell.eq("baseline"),focus.arm,focus.cell)
    for (panel,rate),t in focus.groupby(["panel","rate"]):
        p=t.pivot(index="lead",columns="method",values="mse")
        render(p,{name:label for name,label in LABELS.items() if name in p},RESULT/f"{panel}_rate{rate}")
    files=("files.csv","common_clock.csv.gz","factorial.csv","native_access.csv","curves.csv",
           *(p.name for p in sorted(RESULT.glob("*.png"))))
    write(RESULT/"receipt.json",dict(code=digest(Path(__file__)),products={k:digest(RESULT/k) for k in files},
         raw_lead_records=len(raw),seeds={str(s):digest(OUT/str(s)/"receipt.json") for s in (42,7,109)},
         independent_confirmation_opened=0,new_native_denoises=0))
    print(len(raw),"physical lead records with original-file pairing",flush=True)


if __name__=="__main__":
    main()
