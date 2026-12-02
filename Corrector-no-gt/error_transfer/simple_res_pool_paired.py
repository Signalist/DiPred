"""Summarize paired file effects without treating overlapping origins or training seeds as independent."""
import argparse

import numpy as np
import pandas as pd

from .data import ROOT
from .simple_res_correspondence import TAG
from .simple_res_pool_origins import TAG as EXTRA
from .simple_res_pool_historical import TAG as HIST

CONTROLS=("simple","pool_fixed_mean","pool_shared","pool_magnitude")
RESULTS=ROOT/"results"


def file_means(cohort,budget,arm,seed):
    if cohort=="historical":
        d=pd.read_csv(RESULTS/(HIST+"_windows.csv.gz"))
        d=d[(d.arm==arm)&(d.seed==seed)&(d.t>=20)&(d.t<200)]
    else:
        name=arm if budget==480 else "long_"+arm
        if cohort=="dev":
            d=pd.read_csv(RESULTS/f"{TAG}_{name}_{seed}_windows.csv.gz").query("t>=20 and t<200")
        elif cohort=="dev_extra":
            d=pd.read_csv(RESULTS/f"{EXTRA}_{name}_{seed}.csv.gz").query("lo==21 and hi==200")
        else:
            raise ValueError(cohort)
    return d.groupby(["condition","file"]).mse.mean()


def paired(cohort,budget,control):
    arms=("pool_fixed",control)
    table={}
    for arm in arms:
        seeds=pd.concat([file_means(cohort,budget,arm,seed).rename(seed) for seed in (42,7)],axis=1)
        assert len(seeds)==12 and not seeds.isna().any().any()
        table[arm]=seeds.mean(axis=1)
    files=pd.DataFrame(table)
    assert not files.isna().any().any()
    rng=np.random.default_rng(20261202)
    reps=[]
    for _,group in files.groupby(level="condition"):
        m=group[list(arms)].to_numpy()
        reps.append(m[rng.integers(0,len(m),size=(10000,len(m)))].mean(1))
    v=np.mean(reps,axis=0)
    low,high=np.percentile(100*(1-v[:,0]/v[:,1]),[2.5,97.5])
    by_re=files.groupby(level="condition").mean()
    gain=100*(1-by_re[arms[0]].mean()/by_re[arms[1]].mean())
    return dict(cohort=cohort,budget=budget,control=control,files=len(files),
                better_file=int((files[arms[0]]<files[arms[1]]).sum()),
                better_re=int((by_re[arms[0]]<by_re[arms[1]]).sum()),re_count=len(by_re),
                paired_gain_pct=gain,file_bootstrap_p025=low,file_bootstrap_p975=high)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--historical",action="store_true");args=p.parse_args()
    results=[paired(cohort,budget,control) for cohort in ("dev","dev_extra") for budget in (480,960) for control in CONTROLS]
    if args.historical:
        results.extend(paired("historical",960,control) for control in CONTROLS)
    df=pd.DataFrame(results);df.to_csv(RESULTS/"simple_res_pool_paired_summary.csv",index=False)
    print(df.to_string(index=False))
