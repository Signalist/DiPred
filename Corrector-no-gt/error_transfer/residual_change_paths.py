"""Measure changes in the actual field error across windows of each independently issued trajectory."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import ROOT,Episodes
from .residual_change_closed import ARMS, build,paths,release
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue

R=ROOT/"results"


@torch.inference_mode()
def collect(seed,native,dev):
    pool,pool_sha=load("long_pool_fixed",seed,native)
    results=[]
    for arm in ("pool_fixed",*ARMS):
        if arm=="pool_fixed":
            net=None;digest=pool_sha
        else:
            net,_=build(arm,seed,12)
            selected,end,_=paths(arm,seed,12)
            assert torch.load(end,map_location="cpu")["step"]==320
            net.load_state_dict(torch.load(selected,map_location="cpu")["model"]);digest=sha(selected)
        for case in dev.cases(400,"dev"):
            seq=dev.load([case],400);h=seq[:,:,:20].contiguous();prev=None
            means=[];squares=[];waves=[]
            for t in range(0,400,20):
                if net is None:h,_=issue(pool,native,h,"simple")
                else:h,_,prev=release(pool,native,net,h,prev)
                err=(h-seq[:,:,20+t:40+t]).double();mean=err.mean(2)
                means.append(mean);squares.append(err.square().mean());waves.append((err-mean[:,:,None]).square().mean())
            all_means=torch.stack(means)
            for lo,hi in ((21,200),(161,200),(201,400)):
                start,end=(lo-1)//20,hi//20;m=all_means[start:end]
                center=m.mean(0)
                total=float(torch.stack(squares[start:end]).mean())
                constant=float(center.square().mean());evolving=float((m-center).square().mean())
                wave=float(torch.stack(waves[start:end]).mean())
                assert abs(total-constant-evolving-wave)<1e-14
                row=dict(file=case["file"],origin=case["start"],condition=case["re"],arm=arm,seed=seed,
                    lo=lo,hi=hi,total=total,constant=constant,evolving=evolving,within=wave,weight_sha256=digest)
                for lag in (1,2,4):
                    j=max(lag,start)
                    row[f"change_{20*lag}"]=float((all_means[j:end]-all_means[j-lag:end-lag]).square().mean())
                results.append(row)
        print("error path",arm,seed,flush=True)
    return pd.DataFrame(results)


def summarize(d):
    keys=["condition","file","origin","lo","hi","seed"]
    cols=["total","constant","evolving","within","change_20","change_40","change_80"]
    w=d[d.arm=="evolve"]
    rows=[]
    for arm in ("pool_fixed","direct","reset","flat"):
        z=w.merge(d[d.arm==arm][keys+cols],on=keys,suffixes=("","_ref"),validate="one_to_one")
        assert len(z)==len(w)
        for (seed,lo,hi),part in z.groupby(["seed","lo","hi"]):
            f=part.groupby(["condition","file"])[cols+[v+"_ref" for v in cols]].mean()
            g=f.groupby("condition").mean()
            for re,val in [("equal_Re",g.mean()),*g.iterrows()]:
                rec=dict(seed=seed,lo=lo,hi=hi,control=arm,condition=re)
                for c in cols[:4]:
                    rec[c+"_pp"]=100*(val[c+"_ref"]-val[c])/val.total_ref
                for c in cols[4:]:
                    rec[c+"_gain_pct"]=100*(1-val[c]/val[c+"_ref"])
                rows.append(rec)
    return pd.DataFrame(rows)


if __name__=="__main__":
    native=Native();dev=Episodes("dipred","dev")
    d=pd.concat([collect(seed,native,dev) for seed in (42,7)],ignore_index=True)
    d.to_csv(R/"residual_change_paths_records.csv.gz",index=False)
    s=summarize(d)
    s.to_csv(R/"residual_change_paths_summary.csv",index=False)
    print(s.query('lo==21 and hi==200 and condition=="equal_Re"').to_string(index=False))
