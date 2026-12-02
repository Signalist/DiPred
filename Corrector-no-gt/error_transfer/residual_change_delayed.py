"""Test whether a forecast of a future error change adds to an estimate at delivery time."""
import argparse

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .residual_change import ChangeHead, dataset, files
from .residual_change_anticipation import Anticipate, LEADS, inputs, prepare

ARMS=("signed","magnitude","current","measured")


@torch.inference_mode()
def gather(seed,role):
    raw=dataset(seed,role)
    d=prepare(raw)
    reader=ChangeHead(12,"evolve").to(device="cuda",memory_format=torch.channels_last_3d)
    reader.load_state_dict(torch.load(files(seed,"evolve",12)[0],map_location="cpu")["model"])
    nets={}
    for arm in ARMS:
        net=Anticipate().to(device="cuda",memory_format=torch.channels_last)
        path=ROOT/"weights"/f"residual_change_anticipation_{arm}_{seed}.pt"
        net.load_state_dict(torch.load(path,map_location="cpu")["model"])
        nets[arm]=net
    rows=[]
    for start in range(0,len(d["cases"]),8):
        ids=list(range(start,min(start+8,len(d["cases"]))))
        prev=None;estimates=[];issued_mse=[]
        for j in range(10):
            prev=reader(raw["x"][ids,j],prev)
            estimates.append(prev.mean(2))
            gain=(2*prev*raw["e"][ids,j]-prev.square()).mean((1,2,3,4))
            issued_mse.append(d["base"][ids,j]-gain)
        for n in range(2,6):
            for arm,net in nets.items():
                future=net(inputs(d,ids,n,arm))
                for k,lag in enumerate(LEADS):
                    m=n+lag
                    # e denotes the remaining error before the signed estimate at delivery.
                    e=d["error"][ids,m]-estimates[m]
                    stale=estimates[n]-estimates[m]
                    signal=future[:,k]
                    pool_mse=d["base"][ids,m]
                    # Adding a constant field to each physical frame affects only its window mean.
                    base=issued_mse[m]
                    terms=[(a*b).mean((1,2,3)) for a,b in ((stale,stale),(stale,signal),(signal,signal),(stale,e),(signal,e))]
                    vals=torch.stack([*terms,base,pool_mse],1).cpu().tolist()
                    for case,values in zip(d["cases"][start:start+len(ids)],vals):
                        rows.append(dict(role=role,arm=arm,seed=seed,file=case[0],origin=case[1],condition=case[2],
                            issued_through=(n+1)*20,lead=lag*20,**dict(zip(("ss","sf","ff","se","fe","base","pool_mse"),values))))
    return pd.DataFrame(rows)


def calibrate(data):
    summaries=[];raw=[]
    for (arm,lead),sub in data.groupby(["arm","lead"]):
        fit=sub[sub.role=="fit"].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean().mean()
        gram=np.array([[fit.ss,fit.sf],[fit.sf,fit.ff]])
        xy=np.array([fit.se,fit.fe])
        a,b=np.linalg.pinv(gram, rcond=1.e-10)@xy
        old=fit.se/fit.ss if fit.ss>0 else 0.
        z=sub.copy()
        z["gain"]=2*(a*z.se+b*z.fe)-a*a*z.ss-2*a*b*z.sf-b*b*z.ff
        z["stale_gain"]=2*old*z.se-old*old*z.ss
        z["a"],z["b"],z["a_stale"]=a,b,old
        raw.append(z)
        for role,q in z.groupby("role"):
            vals=["gain","stale_gain","base","pool_mse"]
            f=q.groupby(["condition","file"])[vals].mean()
            strata=f.groupby(level=0).mean()
            for re,v in [("equal_Re",strata.mean()),*strata.iterrows()]:
                r=f if re=="equal_Re" else f.xs(re)
                summaries.append(dict(role=role,seed=int(q.seed.iloc[0]),arm=arm,lead=lead,condition=re,
                    a_stale=old,a=a,b=b,relative_to_fresh_pct=100*v.gain/v.base,
                    relative_to_fresh_and_stale_pct=100*(v.gain-v.stale_gain)/(v.base-v.stale_gain),
                    better_than_stale=int((r.gain>r.stale_gain).sum()),files=len(r)))
    return pd.concat(raw,ignore_index=True),pd.DataFrame(summaries)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);a=p.parse_args()
    for seed in a.seeds:
        data=pd.concat([gather(seed,role) for role in ("fit","dev")],ignore_index=True)
        records,summary=calibrate(data)
        tag=f"residual_change_delayed_{seed}"
        records.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
        summary.to_csv(ROOT/"results"/(tag+"_summary.csv"),index=False)
        print(summary.query('role=="dev" and condition=="equal_Re"')[["arm","lead","relative_to_fresh_and_stale_pct","better_than_stale"]].to_string(index=False))
