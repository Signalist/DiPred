"""Compare one-state and parallel heads at equal longer budgets and all seeds."""

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from budget_split_state import OUT as PRIOR_BUDGET
from fit_blend import SEEDS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, HERE, OUT as MAIN, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, METRICS, read
from score_split_state import SCOPES, book, comparisons
from split_state_data import FROZEN, PRIOR, assemble

OUT=HERE/"long_budget"
ARMS=("parallel_native","one_native")
STEPS=(480,960,1440)


def run(rows,raw,stamp,tag,seed):
    p,y,w,_,allowed,views,parents=prepare(rows,raw,stamp,tag)
    a=MAIN/str(seed)/str(tag)
    seeds=(seed,seed+159,seed+160)
    schedule=np.concatenate([draws(rows,allowed,s) for s in seeds])
    assert not rows.fold.iloc[schedule.ravel()].eq(tag).any()
    pinned=PRIOR/str(seed)/str(tag)
    trusted(pinned,"draws.csv.gz")
    old=pd.read_csv(pinned/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    assert np.array_equal(old,schedule[:480])
    path=OUT/str(seed)/str(tag)
    path.mkdir(exist_ok=True,parents=True)
    note=path/"definition.json"
    write(note,dict(code=digest(Path(__file__)),protocol=digest(HERE/"LONG_BUDGET.md"),data=stamp,parents=parents,
                    schedule_seeds=list(seeds),early_fit=digest(a/"receipt.json"),scope=tag,seed=seed))
    refits={}
    deltas={}
    chosen=np.arange(len(rows))[::max(1,len(rows)//24)][:24]
    example=type(p)(**{k.name:getattr(p,k.name)[chosen] for k in fields(p)})
    updates=0
    for arm in ARMS:
        if seed==FROZEN and arm=="parallel_native":
            dest=PRIOR_BUDGET/str(seed)/str(tag)/arm
            trusted(dest,"step1440.pt")
        else:
            dest=path/arm
            fit(p,y,w,schedule,dest,arm,seed,digest(note),checkpoints=STEPS)
            updates+=len(schedule)
        refits[arm]=dest
        after,d,_=predict(example,arm,dest/"step480.pt")
        before,_,_=predict(example,arm,a/arm/"step480.pt")
        rms=float((after-before).square().mean().sqrt())
        assert rms<2e-6 and rms<.001*float(d.square().mean().sqrt())
        deltas[arm]=rms
        print(seed,tag,arm,"long training ready; replay RMS",rms,flush=True)
    for scope,r,x,pack,ids,links in views:
        current=stamp if scope.startswith("source") else data(scope)[2]
        pp,query=assemble(r,x,pack,ids,current,tag,scope)
        out=[]
        for stage in STEPS:
            output_rows(out,r.iloc[ids],BASE,stage,seed,pp.centre.cpu(),x["y"][ids],pp.centre.cpu())
            for arm,p_ in refits.items():
                v,_,_=predict(pp,arm,p_/f"step{stage}.pt")
                output_rows(out,r.iloc[ids],arm,stage,seed,v.cpu(),x["y"][ids],pp.centre.cpu())
        out_dir=path/scope
        out_dir.mkdir(exist_ok=True)
        pd.DataFrame(out).to_csv(out_dir/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(out_dir,scope=scope,centre=links,query=query,seed=seed,new_native_denoises=0,new_confirmation_opened=0)
        print(seed,tag,scope,"scored",flush=True)
    save(path,key=digest(note),scope=tag,seed=seed,updates=updates,initial_replay_rms=deltas,
         fits={a:digest(p/"receipt.json") for a,p in refits.items()},new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    z=[]
    for seed in SEEDS:
        for tag in range(4) if scope.startswith("source") else ("deployment",):
            z.append(read(OUT/str(seed)/str(tag)/scope,"physical_leads.csv.gz"))
    v=book(pd.concat(z,ignore_index=True),list(SEEDS))
    p=comparisons(v,pd.DataFrame(columns=KEYS),checks={a:(BASE,*ARMS) for a in ARMS})
    root=OUT/"scores"/scope
    root.mkdir(exist_ok=True,parents=True)
    p.to_csv(root/"paired.csv",index=False)
    v.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(root/"absolute.csv",index=False)
    save(root,scope=scope,seeds=list(SEEDS),code=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(p.query('rate=="pooled" and seed=="mean_seed" and metric=="mse" and arm=="one_native"')[
        ["domain","checkpoint","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--mode",choices=("source","deployment","score"),required=True)
    arg.add_argument("--seed",type=int,choices=SEEDS,default=42)
    a=arg.parse_args()
    if a.mode=="score":
        for s in SCOPES:
            score(s)
    else:
        setup()
        r,x,s=data("source")
        for fold in ("deployment",) if a.mode=="deployment" else range(4):
            run(r,x,s,fold,a.seed)
