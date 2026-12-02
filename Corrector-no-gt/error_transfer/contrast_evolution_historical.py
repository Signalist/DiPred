"""Freeze and check whether rolling temporal signs transfer to the previously used historical split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, records, sha
from .contrast_evolution import release, paths
from .contrast_evolution_score import components, load
from .data import ROOT, Episodes
from .metrics import record
from .simple_res_dynamics_score import PERIODS
from .simple_res_pool_long import paths as pool_paths

TAG="contrast_evolution_historical"
R=ROOT/"results"
FREEZE=R/(TAG+"_freeze.json")
# Weights and forward policies are specified separately. Fixed-weight interventions share the frozen candidate.
ARMS=(("dynamic","dynamic"),("initial_sign","initial_sign"),("initial_value","initial_value"),
      ("dynamic","initial_sign"),("dynamic","initial_value"))


def spec():
    locks={}
    for seed in (42,7):
        for arm in ("dynamic","initial_sign","initial_value"):
            best,end,_=pool_paths("pool_fixed",seed) if arm=="dynamic" else paths(arm,seed)
            chosen,last=(torch.load(f,map_location="cpu") for f in (best,end))
            assert last["step"]==960
            locks[f"{arm}_{seed}"]=dict(weight=sha(best),last=sha(end),selected_step=chosen["step"])
    return dict(main="dynamic/dynamic vs separately retrained initial_sign/initial_sign",cohort="previously used historical NACA test files",
        origins=[0,400],seeds=[42,7],horizon=400,primary=[21,200],auxiliary_periods=[list(p) for p in PERIODS],
        arms=[list(a) for a in ARMS],aggregation="means within file then within Re then equal Re; pair the two seeds per file",
        evidence="positive gain in both seeds and a positive lower descriptive 95% file-paired interval for primary contrast",
        denominator="MSE of the corresponding timing control",bootstrap_within_re=10000,bootstrap_seed=7319,
        weights=locks,backbone=sha(CHECKPOINT),previous_formal_freeze=sha(R/"simple_res_pool_historical_freeze.json"),
        code={f:sha(ROOT/f) for f in ("contrast_evolution.py","simple_res_velocity.py","contrast_evolution_score.py",
                                       "contrast_evolution_historical.py","data.py","metrics.py","../flow.py")})


def freeze():
    data=spec()
    if FREEZE.exists():
        assert json.loads(FREEZE.read_text())==data
    else:
        assert not list(R.glob(TAG+"*_windows.csv.gz"))
        FREEZE.write_text(json.dumps(data,indent=2)+"\n")
    print("frozen",sha(FREEZE))


@torch.inference_mode()
def score():
    config=json.loads(FREEZE.read_text());assert config==spec()
    native=Native();d=Episodes("dipred","test")
    cases=d.cases(400,"test")
    train={r["file"] for r in records("train")+records("development")}
    assert len(cases)==24 and len({c["file"] for c in cases})==12 and not train.intersection(c["file"] for c in cases)
    trace=[];rows=[];parts=[]
    def check(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    handle=native.net.net.register_forward_pre_hook(check)
    try:
        for seed in config["seeds"]:
            for arm,mode in ARMS:
                head,hs=load(arm,seed,native)
                assert hs==config["weights"][f"{arm}_{seed}"]["weight"]
                label=f"{arm}/{mode}"
                for c in cases:
                    seq=d.load([c],400);h=seq[:,:,:20].contiguous();state=None;err=[]
                    for t in range(0,400,20):
                        trace.clear();h,state,_=release(head,native,h,state,mode)
                        assert trace==[99,66,33,0] and h.isfinite().all()
                        y=seq[:,:,20+t:40+t]
                        record(rows,"dipred",seed,"historical",label,[c],t,h,y)
                        rows[-1]["weight_sha256"]=hs
                        err.append(h-y)
                    for lo,hi in PERIODS:
                        i,j=(lo-1)//20,hi//20
                        scores=components(err[i:j])
                        if i>0:
                            means=torch.stack([e.mean(2) for e in err[i-1:j]]).double()
                            scores["window_change"]=float(means.diff(dim=0).square().mean())
                        parts.append(dict(file=c["file"],origin=c["start"],condition=c["re"],arm=label,seed=seed,
                                          lo=lo,hi=hi,**scores))
                print(seed,label,flush=True)
    finally:handle.remove()
    windows=pd.DataFrame(rows)
    # Formal candidate is identical to its existing historical release.
    original=pd.read_csv(R/"simple_res_pool_historical_windows.csv.gz").query('arm=="pool_fixed"')
    keys=["file","condition","origin","seed","t"]
    pair=windows[windows.arm=="dynamic/dynamic"].merge(original[keys+["mse"]],on=keys,suffixes=("","_archived"),validate="one_to_one")
    assert len(pair)==960 and np.allclose(pair.mse,pair.mse_archived,rtol=1e-6,atol=1e-11)
    windows.to_csv(R/(TAG+"_windows.csv.gz"),index=False)
    pd.DataFrame(parts).to_csv(R/(TAG+"_parts.csv.gz"),index=False)


def summarize():
    data=pd.read_csv(R/(TAG+"_parts.csv.gz"))
    keys=["condition","file","origin","seed","lo","hi"]
    metrics=["mse","constant","evolving","within","window_change"]
    rows=[];paired=[]
    for arm,mode in ARMS[1:]:
        control=f"{arm}/{mode}"
        a=data.query('arm=="dynamic/dynamic"')
        b=data[data.arm==control]
        d=a.merge(b[keys+metrics],on=keys,suffixes=("","_ref"),validate="one_to_one")
        assert len(d)==len(a)==len(b)==336
        for (lo,hi),s in d.groupby(["lo","hi"]):
            cols=metrics+[k+"_ref" for k in metrics]
            files=s.groupby(["condition","file","seed"])[cols].mean()
            for seed in (42,7,0):
                g=files.groupby(level=[0,1]).mean() if seed==0 else files.xs(seed,level=2)
                by=g.groupby(level=0).mean()
                for re,v in [("equal_Re",by.mean()),*by.iterrows()]:
                    f=g if re=="equal_Re" else g.xs(re)
                    row=dict(seed=seed,control=control,lo=lo,hi=hi,condition=re,mse=v.mse,ref_mse=v.mse_ref,
                             gain_pct=100*(1-v.mse/v.mse_ref),better=int((f.mse<f.mse_ref).sum()),files=len(f))
                    for k in ("constant","evolving","within"):row[k+"_pp"]=100*(v[k+"_ref"]-v[k])/v.mse_ref
                    if lo>1:row["change_error_gain_pct"]=100*(1-v.window_change/v.window_change_ref)
                    rows.append(row)
                if seed==0 and (lo,hi)==(21,200):
                    rng=np.random.default_rng(7319);rep=[]
                    for _,k in g.groupby(level=0):
                        x=k[["mse","mse_ref"]].to_numpy()
                        rep.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(1))
                    x,y=np.mean(rep,axis=0).T;l,h=np.percentile(100*(1-x/y),[2.5,97.5])
                    v=by.mean()
                    paired.append(dict(control=control,gain_pct=100*(1-v.mse/v.mse_ref),lo_pct=l,hi_pct=h,
                                       better=int((g.mse<g.mse_ref).sum()),files=len(g)))
    pd.DataFrame(rows).to_csv(R/(TAG+"_summary.csv"),index=False)
    pd.DataFrame(paired).to_csv(R/(TAG+"_paired.csv"),index=False)
    print(pd.DataFrame(paired).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["freeze","score","summary"]);a=p.parse_args()
    {"freeze":freeze,"score":score,"summary":summarize}[a.task]()
