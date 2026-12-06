"""Paired trajectory inference and all-20-lead physical plots for the signed tests."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

REPLICATES=4000
KEYS=["role","domain","file","rate"]
DISPLAY={"native":"Native DiPred","simple_refit":"SimpleRes","strong_direct":"Strong direct",
         "fixed_H":"Fixed history","ordinary_logit":"Ordinary convex","old_full":"Prior strong neural",
         "old_history":"Prior history refit","free":"Native free vector","history_free":"History free vector",
         "magnitude_free":"Magnitude free vector","mispaired_free":"Sign-scrambled free vector",
         "history":"History direction","signed":"Signed native direction","magnitude":"Magnitude direction"}

def paired(files,metric,key,a,b):
    readout=files.groupby(KEYS+[key])[metric].mean().unstack(key)
    diffs=readout[[a,b]].dropna()
    rng=np.random.default_rng(210)
    fits=[]
    for ident,part in diffs.groupby(level=["role","domain"]):
        d=part.unstack("rate")
        d=d.loc[d.notna().all(axis=1)]
        if not len(d):
            continue
        u,v=d[a].to_numpy(),d[b].to_numpy()
        if min(float(u.mean()),float(v.mean()))<=0:
            continue
        ix=rng.integers(len(u),size=(REPLICATES,len(u)))
        estimate=np.log(u.mean(0)/v.mean(0))
        sampled=np.log(u[ix].mean(1)/v[ix].mean(1))
        fits.append((estimate,sampled,len(d)))
    if not fits:
        return {}
    point=100*(1-np.exp(np.concatenate([a for a,_,_ in fits]).mean()))
    dist=100*(1-np.exp(np.concatenate([b for _,b,_ in fits],axis=1).mean(1)))
    lo,hi=np.quantile(dist,[.025,.975])
    return dict(gain=point,lower=lo,upper=hi,trajectories=sum(c for _,_,c in fits))

def probe(out):
    cols=["role","domain","file","boundary","rate","lead","direction","mode","target_alignment"]
    raw=pd.read_csv(out/"probe_raw.csv.gz",usecols=cols,low_memory=False)
    p=raw[raw.role.eq("sim_validation")&raw["mode"].eq("fixed")]
    shared=p[(p.rate.eq(1)&p.lead.mod(2).eq(0))|(p.rate.eq(2)&p.lead.le(10))].copy()
    shared["physical_lead"]=np.where(shared.rate.eq(1),shared.lead//2,shared.lead)
    keys=["domain","file","boundary","direction"]
    t=shared.pivot(index=keys+["physical_lead"],columns="rate",values="target_alignment")
    assert t.notna().all().all() and (t.groupby(level=keys).size()==10).all()
    pairs=t.groupby(level=keys).sum().rename(columns={1:"rate1",2:"rate2"})
    pairs["positive1"]=pairs.rate1>0
    pairs["positive2"]=pairs.rate2>0
    pairs["sign_switch"]=pairs.positive1!=pairs.positive2
    pairs.to_csv(out/"same_time_orientation.csv")
    pairs.groupby(["domain","direction"])[["positive1","positive2","sign_switch"]].agg(["sum","count"]).to_csv(out/"orientation_counts.csv")
    files=pd.read_csv(out/"probe_files.csv.gz")
    splits=[(f"{r}_{s}",g) for (r,s),g in files.groupby(["role","scope"])]
    results=[]
    for name,part in splits:
        sel=part.direction.eq("native_perp")
        for a,b in (("signed","magnitude"),("signed","mispaired"),("signed","motion")):
            for metric in ("mse","fixed_energy_mse"):
                x=paired(part[sel],metric,"mode",a,b)
                results.append(dict(scope=name,arm=a,reference=b,metric=metric,**x))
        for other in ("past_perp","native_displaced","native_raw"):
            x=paired(part[part["mode"].eq("fixed")],"oracle_mse","direction","native_perp",other)
            results.append(dict(scope=name,arm="native_perp",reference=other,metric="oracle_mse",**x))
    pd.DataFrame(results).to_csv(out/"probe_paired_intervals.csv",index=False)

def neural(folder):
    files=pd.read_csv(folder/"files.csv.gz")
    available=set(files.arm.unique())
    primary="free" if "history_free" in available else "signed"
    comps=[b for b in ("fixed_H","ordinary_ridge","ordinary_logit","simple_refit","strong_direct","old_full",
                       "old_history","history","history_free","magnitude","mispaired",
                       "magnitude_free","mispaired_free","free") if b in available and b!=primary]
    rows=[]
    splits=[("all_source",files)]+[(r,g) for r,g in files.groupby("role")]
    for loc,g in splits:
        for b in comps:
            for metric in ("mse","first","early5","late5","dynamic","lag1","lag4","common"):
                if metric=="common" and loc!="sim_validation":
                    continue
                for scope,z in [("pooled",g)]+[(str(s),p) for s,p in g.groupby("seed")]:
                    x=paired(z,metric,"arm",primary,b)
                    rows.append(dict(scope=loc,seed=scope,arm=primary,reference=b,metric=metric,**x))
    pd.DataFrame(rows).to_csv(folder/"paired_intervals.csv",index=False)
    figures=folder/"figures"
    figures.mkdir(exist_ok=True)
    f=pd.read_csv(folder/"curves.csv")
    for (role,domain,rate),g in f.groupby(["role","domain","rate"]):
        m=g.groupby(["lead","arm"]).mse.mean().unstack()
        labels={k:v for k,v in DISPLAY.items() if k in m and m[k].notna().all()}
        render(m,labels,figures/f"{role}_{domain}_rate{rate}")
    assert len(list(figures.glob("*.png")))==22

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe",type=Path,default=HERE/"probe_final")
    p.add_argument("--neural",type=Path,nargs="+",default=[HERE/"neural",HERE/"neural_free"])
    a=p.parse_args()
    probe(a.probe)
    for d in a.neural:
        neural(d)
