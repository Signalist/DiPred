"""Measure the value of offline refresh ages at matched physical verification times."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from projected_phase import select, slices
from readout_data import VALID


HERE=Path(__file__).resolve().parent
OUT=HERE/"age"
CENTRES={"ordinary":"combo","strong_history":"h"}
KINDS=("initial","block4","previous")
NAMES=("mse","dynamic","mean_field","lag1","lag4","late5")


def align(index,pool):
    include=index[index.rate.isin((1,2))]
    keys=["role","domain","file","member","boundary"]
    count=include.groupby(keys,dropna=False).rate.nunique()
    assert count.max()==2
    valid=count[count.eq(2)].index
    first,second = (include[include.rate.eq(k)].reset_index().set_index(keys).loc[valid].reset_index() for k in (1,2))
    a,b = (p["index"].to_numpy() for p in (first,second))
    assert (first[keys]==second[keys]).all().all()
    x=pool["x"]
    y=pool["y"]
    assert torch.equal(x[a,:,-1],x[b,:,-1])
    ys = y[a,:,1:20:2]
    assert torch.equal(ys,y[b,:,:10])
    assert np.allclose(first.time_observed,second.time_observed,atol=1e-7)
    assert np.allclose(second.dt,2*first.dt,atol=1e-8)
    return first,second,ys


def changes(residual):
    n=residual.shape[2]
    t=torch.arange(n,device=residual.device)
    yield "fixed",torch.zeros_like(residual)
    positions = (torch.zeros(n,dtype=torch.long,device=t.device),(t-1).clamp_min(0)//4*4,(t-1).clamp_min(0))
    for name,ix in zip(KINDS,positions):
        d=residual.index_select(2,ix).clone()
        d[:,:,0]=0
        yield name,d


def error_statistics(e,d):
    corrected=e-d
    avg=corrected.mean(2,keepdim=True)
    return torch.stack((corrected.square().flatten(1).mean(1),(corrected-avg).square().flatten(1).mean(1),
        avg.square().flatten(1).mean(1),corrected.diff(dim=2).square().flatten(1).mean(1),
        (corrected[:,:,4:]-corrected[:,:,:-4]).square().flatten(1).mean(1),
        corrected[:,:,-5:].square().flatten(1).mean(1),
        d.square().flatten(1).mean(1),(d*e).flatten(1).mean(1)),dim=-1)


def score_case(rows,e,early=None):
    result=[]
    options=list(changes(e))
    if early is not None:
        options.append(("native_one_faster",early))
    for name,v in options:
        for filt in ("raw","zero_mean"):
            d=v.clone()
            if filt=="zero_mean":
                start=0 if name=="native_one_faster" else 1
                d[:,:,start:]-=d[:,:,start:].mean(2,keepdim=True)
            if name!="native_one_faster":
                assert torch.count_nonzero(d[:,:,0])==0
            v0 = error_statistics(e,d)
            score_names=(*NAMES,"energy","dot")
            result.extend(dict(row,arm=name,direction=filt,**dict(zip(score_names,f))) for row,f in zip(rows,v0.tolist()))
    return result


@torch.inference_mode()
def scores(index,pool,panel):
    table=[]
    if panel=="activity":
        for s in slices(len(index),batch=16):
            for k,name in CENTRES.items():
                tags=[dict(row,anchor=k,comparison="all_twenty") for row in index.iloc[s].to_dict("records")]
                table.extend(score_case(tags,pool["y"][s]-pool[name][s]))
    else:
        a,b,y=align(index,pool)
        for tag,case in (("fine_on_common_grid",a),("coarse_on_common_grid",b)):
            p=case["index"].to_numpy()
            for k,name in CENTRES.items():
                predicted=pool[name][p]
                if tag=="fine_on_common_grid":
                    fine_previous=pool["y"][p,:,0:19:2]-predicted[:,:,0:19:2]
                    e=y-predicted[:,:,1:20:2]
                else:
                    fine_previous=None
                    e=y-predicted[:,:,:10]
                tags=[dict(row,anchor=k,comparison=tag) for row in case.to_dict("records")]
                table.extend(score_case(tags,e,fine_previous))
    return pd.DataFrame(table)


def summary(raw,p):
    keys=["role","domain","file","rate","stratum","anchor","direction","comparison","arm"]
    f=raw.groupby(keys)[list(NAMES)].mean().reset_index()
    f.to_csv(p/"files.csv",index=False)
    out=[]
    for (d,s,anchor,filt,case),a in f.groupby(["domain","stratum","anchor","direction","comparison"]):
        for mode in sorted(set(a.arm)-{"fixed"}):
            for metric in NAMES:
                z=paired(a[a.arm.isin((mode,"fixed"))],metric,"arm",mode,"fixed")
                out.append(dict(domain=d,stratum=s,anchor=anchor,direction=filt,comparison=case,
                                arm=mode,reference="fixed",metric=metric,**z))
    pd.DataFrame(out).to_csv(p/"paired.csv",index=False)


def main():
    device()
    native_defaults()
    result = dict(code=digest(Path(__file__)),offline_only=True,native_calls=0,confirmation_opened=0,panels={})
    for panel in ("activity","canonical"):
        if panel=="activity":
            pool,index,origin=select("development")
            identity=origin["cache_sha"]
        else:
            pool,index,identity=load_pool(VALID)
            index["stratum"]="canonical"
        raw=scores(index,pool,panel)
        p=OUT/panel
        p.mkdir(parents=True,exist_ok=True)
        raw.to_csv(p/"windows.csv.gz",index=False)
        summary(raw,p)
        n=raw[["role","domain","file","rate","origin","member"]].drop_duplicates().shape[0]
        result["panels"][panel]=dict(original_issue_windows=n,rows=len(raw),cache=identity)
        print("Measured offline refresh age on",n,panel,"issued windows.",flush=True)
    (OUT/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
