"""Bootstrap files within fixed Reynolds numbers for the matched source-timing comparisons."""
import numpy as np
import pandas as pd
from .data import ROOT
from .contrast_evolution import TAG,TRAIN_ARMS

R=ROOT/"results"


def effect(cohort,control,intervention):
    names=[("dynamic","dynamic"),("dynamic" if intervention else control,control)]
    panels=[]
    for arm,mode in names:
        seeds=[]
        for seed in (42,7):
            d=pd.read_csv(R/f"{TAG}_{cohort}_{arm}_{mode}_{seed}_parts.csv.gz")
            d=d.query('lo==21 and hi==200 and source=="issued"')
            seeds.append(d.groupby(["condition","file"]).mse.mean().rename(seed))
        f=pd.concat(seeds,axis=1)
        assert not f.isna().any().any() and len(f)==12
        panels.append(f.mean(axis=1))
    table=pd.concat(panels,axis=1);table.columns=["dynamic","control"]
    by=table.groupby(level=0).mean()
    gain=100*(1-by.dynamic.mean()/by.control.mean())
    rng=np.random.default_rng(7319)
    res=[]
    for _,group in table.groupby(level=0):
        v=group.to_numpy()
        res.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(1))
    a,b=np.mean(res,axis=0).T
    lo,hi=np.percentile(100*(1-a/b),[2.5,97.5])
    return dict(cohort=cohort,kind="fixed_weights" if intervention else "retrained",control=control,
                gain_pct=gain,bootstrap_lo=lo,bootstrap_hi=hi,better=int((table.dynamic<table.control).sum()),
                better_re=int((by.dynamic<by.control).sum()),files=len(table),conditions=len(by))


if __name__=="__main__":
    rows=[effect(c,a,i) for c in ("dev","extra") for i in (True,False) for a in TRAIN_ARMS]
    d=pd.DataFrame(rows);d.to_csv(R/(TAG+"_paired.csv"),index=False)
    print(d.round(3).to_string(index=False))
