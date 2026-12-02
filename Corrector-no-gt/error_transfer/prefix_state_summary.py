"""File-paired comparisons for measured-prefix states and conditional precision on autonomous histories."""
import argparse

import numpy as np
import pandas as pd

from .data import ROOT
from .simple_res_dynamics_score import PERIODS
from .prefix_state_closed import scored_name as prefix_name
from .error_chain_closed import scored_name as chain_name

R=ROOT/"results"


def baseline(arm,seed,extra):
    short="no_corrector_0" if arm=="no_corrector" else f"long_{arm}_{seed}"
    if extra:
        return pd.read_csv(R/f"simple_res_pool_origins_{short}.csv.gz")
    d=pd.read_csv(R/f"simple_res_correspondence_{short}_windows.csv.gz")
    result=[]
    for lo,hi in PERIODS:
        s=d[(d.t>=lo-1)&(d.t<hi)].groupby(["file","condition","origin"])[["mse","dc"]].mean().reset_index()
        result.append(s.assign(lo=lo,hi=hi,within=s.mse-s.dc))
    return pd.concat(result)


def cases(family,stage,seed,extra):
    if family=="shape":
        fun=lambda arm,act:f"error_chain_shape_replay_{arm}_{seed}_{act}_dev"
        arms=("shape","amplitude","strength_only")
        modes=("fixed",)
    elif family=="chain":
        fun=lambda arm,act:chain_name(stage,arm,12,seed,act,extra)
        arms=("joint","local","constant")
        modes=("local","global","reverse_change","clear") if stage=="closed" and not extra else ()
    else:
        fun=lambda arm,act:prefix_name(stage,arm,12,seed,act,extra)
        arms=("ordered","unordered","endpoints")
        modes=("reverse","mean_release") if stage=="closed" and not extra else ()
    tables={a:baseline(a,seed,extra) for a in ("simple","pool_fixed","no_corrector")}
    for arm in arms:
        for action in ("normal",)+(modes if arm==arms[0] else ()):
            label=arm if action=="normal" else arm+"@"+action
            tables[label]=pd.read_csv(R/(fun(arm,action)+"_parts.csv.gz"))
    return arms[0],tables


def summarize(family,stage,extra):
    rows=[];paired=[]
    for seed in (42,7):
        candidate,tables=cases(family,stage,seed,extra)
        for control,d in tables.items():
            if control==candidate:continue
            keys=["file","condition","origin","lo","hi"]
            m=tables[candidate].merge(d[keys+["mse","within"]],on=keys,validate="one_to_one",suffixes=("","_ref"))
            for (lo,hi),a in m.groupby(["lo","hi"]):
                assert len(a)==(36 if extra else 24)
                f=a.groupby(["condition","file"])[["mse","within","mse_ref","within_ref"]].mean()
                if lo==21 and hi==200:
                    paired.append(f.assign(seed=seed,control=control).reset_index())
                g=f.groupby(level=0).mean()
                for cond,v in [("equal_Re",g.mean()),*g.iterrows()]:
                    by=f if cond=="equal_Re" else f.xs(cond)
                    rows.append(dict(arm=candidate,seed=seed,control=control,lo=lo,hi=hi,condition=cond,mse=v.mse,
                        ref_mse=v.mse_ref,gain_pct=100*(1-v.mse/v.mse_ref),within_pp=100*(v.within_ref-v.within)/v.mse_ref,
                        better=int((by.mse<by.mse_ref).sum()),files=len(by)))
    paired=pd.concat(paired);boot=[]
    for control,arm in paired.groupby("control"):
        assert len(arm)==24
        f=arm.groupby(["condition","file"])[["mse","mse_ref"]].mean()
        rng=np.random.default_rng(1967);rep=[]
        for _,k in f.groupby(level=0):
            z=k.to_numpy();rep.append(z[rng.integers(len(z),size=(10000,len(z)))].mean(axis=1))
        a,b=np.mean(rep,axis=0).T
        l,h=np.percentile(100*(1-a/b),[2.5,97.5]);v=f.groupby(level=0).mean().mean()
        boot.append(dict(control=control,gain_pct=100*(1-v.mse/v.mse_ref),lo_pct=l,hi_pct=h,
                         better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    stem={"prefix":"prefix_state","shape":"error_chain_shape","chain":"error_chain"}[family]+"_"+stage+("_extra" if extra else "_dev")
    pd.DataFrame(rows).to_csv(R/(stem+"_release_summary.csv"),index=False)
    pd.DataFrame(boot).to_csv(R/(stem+"_paired.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--families",nargs="+",choices=("prefix","chain","shape"),default=("prefix","chain","shape"))
    a=p.parse_args()
    for f in a.families:
        for stage in (("common","closed") if f!="shape" else ("common",)):
            for extra in ((False,True) if stage=="closed" else (False,)):summarize(f,stage,extra)
