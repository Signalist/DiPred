"""Pair the signed-training and matched endpoint-training closed-loop results."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import sha
from .boundary_supervision import ARMS, R, STEPS, STRIDE, SUPERVISION, TAG, paths
from .matched_full_score import KEYS, TAG as MATCHED, name as matched


def summarize(seeds):
    summary,paired,edges,meta=[],[],[],[]
    for seed in seeds:
        stages={}
        changes={}
        cfg={}
        calls={}
        for arm in ARMS:
            root=f"{TAG}_{arm}_{seed}"
            best,last,_=paths(arm,seed)
            chosen=torch.load(best,map_location="cpu")
            state=torch.load(last,map_location="cpu")
            assert state["config"]==chosen["config"]
            assert chosen["step"]==min(state["curve"],key=lambda v:v["primary"])["step"]
            assert state["step"]==STEPS and chosen["config"]["span"]==STRIDE and chosen["config"]["weight"]==SUPERVISION
            meta.append(dict(seed=seed,arm=arm,selected_step=chosen["step"],sample_calls=state["calls"],
                             seconds=state["seconds"],parameters=chosen["config"]["parameters"],sha256=sha(best)))
            cfg[arm]=state["config"]
            calls[arm]=state["calls"]
            stages[arm]=pd.read_csv(R/f"{root}_parts.csv.gz")
            changes[arm]=pd.read_csv(R/f"{root}_change.csv.gz")
            for frame,n in ((stages[arm],144),(changes[arm],456)):
                assert len(frame)==n and frame.weight_sha256.unique().tolist()==[sha(best)]
                assert not frame.isna().any().any()
            stages[arm]=stages[arm][KEYS+["mse","within"]]
        assert len(set(calls.values()))==len({v["schedule"] for v in cfg.values()})==1
        assert len({cfg[k]["parameters"] for k in ("signed","endpoint","field")})==1
        assert len({cfg[k]["parent"] for k in ("signed","endpoint","field")})==1
        stages["parent_independent"]=pd.read_csv(R/f"{matched('independent',seed)}_parts.csv.gz")[KEYS+["mse","within"]]
        stages["parent_simple"]=pd.read_csv(R/f"{matched('matched_simple',seed)}_parts.csv.gz")[KEYS+["mse","within"]]
        for control,table in stages.items():
            if control=="signed":
                continue
            rows=stages["signed"].merge(table,on=KEYS,suffixes=("","_ref"),validate="one_to_one")
            for (lo,hi),d in rows.groupby(["lo","hi"]):
                assert len(d)==24
                values=["mse","mse_ref","within","within_ref"]
                per_file=d.groupby(["condition","file"])[values].mean()
                if (lo,hi)==(21,200):
                    paired.append(per_file.assign(seed=seed,control=control).reset_index())
                re=per_file.groupby(level=0).mean()
                for condition,x in [("equal_Re",re.mean()),*re.iterrows()]:
                    summary.append(dict(seed=seed,lo=lo,hi=hi,condition=condition,control=control,
                        gain_pct=100*(1-x.mse/x.mse_ref),within_pp=100*(x.within_ref-x.within)/x.mse_ref,
                        mse=x.mse,ref_mse=x.mse_ref))
        for arm,table in changes.items():
            for lo,hi in ((21,40),(21,200),(161,200),(201,400)):
                d=table[(table.t>=lo-1)&(table.t<hi)].groupby(["condition","file"])[["mse","energy"]].mean()
                re=d.groupby(level=0).mean()
                for condition,x in [("equal_Re",re.mean()),*re.iterrows()]:
                    edges.append(dict(seed=seed,lo=lo,hi=hi,condition=condition,arm=arm,
                                      explained_pct=100*(1-x.mse/x.energy),mse=x.mse,energy=x.energy))
    rows=[]
    for control,d in pd.concat(paired).groupby("control"):
        per_file=d.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        rng=np.random.default_rng(460)
        replicates=[]
        for _,g in per_file.groupby(level=0):
            values=g.to_numpy()
            replicates.append(values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1))
        a,b=np.mean(replicates,axis=0).T
        l,h=np.percentile(100*(1-a/b),(2.5,97.5))
        v=per_file.groupby(level=0).mean().mean()
        rows.append(dict(control=control,gain_pct=100*(1-v.mse/v.mse_ref),p025=l,p975=h,
                         files=len(per_file),better=int((per_file.mse<per_file.mse_ref).sum()),seeds=len(seeds)))
    for suffix,records in (("paired",rows),("summary",summary),("changes",edges)):
        pd.DataFrame(records).to_csv(R/f"{TAG}_{suffix}.csv",index=False)
    (R/f"{TAG}_budget.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(pd.DataFrame(rows).round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    summarize(p.parse_args().seeds)
