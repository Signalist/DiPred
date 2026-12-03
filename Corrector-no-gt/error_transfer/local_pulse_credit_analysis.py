"""Distinguish local pulse susceptibility, direction selection and spatial selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import sha
from .history_perturbation_score import aggregate
from .local_pulse_credit import MODES, R, TAG
from .local_pulse_credit_score import KEY, apply, gains, measures, path, restore
from .parent_innovation_denoising_score import gain_difference
from . import local_pulse_credit_score

POLICIES = ("none","learned","known_sign","known_location","known_shape","known_mode","known_both")


def energy_transfer(seeds):
    rows,paired = [],[]
    for seed in seeds:
        data,_,_=measures(seed,"dev")
        data["sign_agrees"]=(data.now_minus-data.now_plus)*(data.next_minus-data.next_plus)>0
        for (half,region,kind),a in data.groupby(["half","region","kind"]):
            v=aggregate(a,["input_energy","next_odd","next_even","sign_agrees"])
            for c,m in [("equal_Re",v.mean()),*v.iterrows()]:
                rows.append(dict(seed=seed,half=half,region=region,kind=kind,condition=c,
                                 amplitude_ratio=(m.next_odd/m.input_energy)**.5,
                                 even_odd_ratio=(m.next_even/m.next_odd)**.5,
                                 sign_agreement_pct=100*m.sign_agrees))
        for (region,kind),d in data.groupby(["region","kind"]):
            v=d.groupby(["condition","file","half"])[["input_energy","next_odd"]].mean().unstack("half")
            # Compare late versus early at matched files and pulse locations.
            rng=np.random.default_rng(10211)
            values=[]
            for _,q in v.groupby(level=0):
                x=q.to_numpy()
                values.append(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1))
            sampled=pd.DataFrame(np.mean(values,axis=0),columns=v.columns)
            choose=lambda q: ((q["next_odd",1]/q["input_energy",1])/(q["next_odd",0]/q["input_energy",0]))**.5
            ratio=choose(v.groupby(level=0).mean().mean())
            bounds=np.percentile(choose(sampled),(2.5,97.5))
            paired.append(dict(seed=seed,region=region,kind=kind,late_over_early=float(ratio),
                               p025=bounds[0],p975=bounds[1],files=len(v)))
    pd.DataFrame(rows).to_csv(R/f"{TAG}_transfer_replication.csv",index=False)
    ci=pd.DataFrame(paired)
    ci.to_csv(R/f"{TAG}_late_early_paired.csv",index=False)
    print(ci.round(4).to_string(index=False),flush=True)


def select(reward, rows, columns):
    values=reward[rows,columns]
    k=int(np.argmax(values))
    return (int(rows[k]),int(columns[k])) if values[k]>0 else None


def factorial(seed):
    d,x,_=measures(seed,"dev")
    state=torch.load(path(seed),map_location="cpu")
    assert state["code"]==sha(Path(local_pulse_credit_score.__file__))
    targets=gains(d,d.prefix_var.to_numpy()[:,None])
    scores={arm:apply(restore(state["arms"][arm],"cpu"),x).numpy() for arm in ("joint","future")}
    rows=[]
    for _key,indices in d.groupby(KEY,sort=False).indices.items():
        subset=d.iloc[indices].sort_values("mode")
        ix=subset.index.to_numpy()
        point=subset.iloc[0]
        for group,mask in (("all",np.ones(len(MODES),dtype=bool)),
                           ("wave",np.array([k!="level" for _,_,k in MODES]))):
            candidates=np.flatnonzero(mask)
            grid_r=np.repeat(candidates,2)
            grid_c=np.tile(np.arange(2),len(candidates))
            for arm,reward in (("joint","joint"),("future","next")):
                predicted=scores[arm][ix]
                observed=targets[reward][ix]
                model_choice=select(predicted,grid_r,grid_c)
                sign=predicted.argmax(axis=1)
                choices=dict(none=None,learned=model_choice,known_sign=None,known_location=None,
                             known_shape=None,known_mode=select(observed,candidates,sign[candidates]),
                             known_both=select(observed,grid_r,grid_c))
                if model_choice is not None:
                    location = MODES[model_choice[0]]
                    keep_shape = np.array([j for j in candidates if MODES[j][2]==location[2]])
                    keep_place = np.array([j for j in candidates if MODES[j][:2]==location[:2]])
                    choices["known_sign"] = select(observed,np.repeat(model_choice[0],2),np.arange(2))
                    choices["known_location"] = select(observed,keep_shape,sign[keep_shape])
                    choices["known_shape"] = select(observed,keep_place,sign[keep_place])
                for policy,choice in choices.items():
                    val=point.base_now,point.base_next
                    if choice is not None:
                        action,side=choice
                        name=("plus","minus")[side]
                        chosen=subset.iloc[action]
                        val=chosen[f"now_{name}"],chosen[f"next_{name}"]
                    rows.append(dict(**{k:point[k] for k in KEY},family=group,readout=arm,policy=policy,
                                     mode=-1 if choice is None else choice[0],
                                     sign=0 if choice is None else 1-2*choice[1],
                                     mse_now=val[0],mse_next=val[1],mse_joint=.5*sum(val)))
    table=pd.DataFrame(rows)
    table.to_csv(R/f"{TAG}_{seed}_factorial_files.csv.gz",index=False)
    result=[]
    for (family,readout),q in table.groupby(["family","readout"]):
        for metric in ("mse_now","mse_next","mse_joint"):
            m=q.groupby(["condition","file","policy"])[metric].mean().unstack("policy")
            for arm in POLICIES[1:]:
                v=(-m).assign(field_energy=m["none"])
                result.append(dict(seed=seed,family=family,readout=readout,metric=metric,candidate=arm,
                                   control="none",**gain_difference(v,arm,"none")))
    final=pd.DataFrame(result)
    final.to_csv(R/f"{TAG}_{seed}_factorial_paired.csv",index=False)
    print(final.query('family=="all" and metric!="mse_now"').round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit-seed",type=int,default=42)
    p.add_argument("--dev-seeds",type=int,nargs="+",default=(42,7))
    a=p.parse_args()
    torch.set_num_threads(1)
    factorial(a.fit_seed)
    energy_transfer(a.dev_seeds)
