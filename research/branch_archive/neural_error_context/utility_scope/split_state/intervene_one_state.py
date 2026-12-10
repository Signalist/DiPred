"""Audit the independently promising single state on the same matched fits."""

import argparse
from pathlib import Path

import pandas as pd

from audit_coverage import write
from fit_blend import STEPS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save
from fit_split_state import BASE, HERE, OUT as MAIN, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, read
from score_split_state import SCOPES, book, comparisons
from split_state_data import FROZEN, assemble

OUT=HERE/"one_state_interventions"
CORE="one_native"
PARALLEL="parallel_native"
INTERVENTIONS={"one_state_reset_retrain":"reset",
               "one_state_stopped_gradient":"detach",
               "one_state_same_weight_reset":"reset"}


def run(rows,raw,stamp,tag):
    p,y,w,_,train,views,parents=prepare(rows,raw,stamp,tag)
    schedule=draws(rows,train,FROZEN)
    assert not rows.fold.iloc[schedule.ravel()].eq(tag).any()
    path=OUT/str(FROZEN)/str(tag)
    prior=MAIN/str(FROZEN)/str(tag)
    path.mkdir(exist_ok=True,parents=True)
    definition=path/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),input=stamp,scope=tag,freeze=parents,
                          old=digest(prior/"receipt.json"),seed=FROZEN,training_steps=len(schedule)))
    sig=digest(definition)
    for arm,mode in list(INTERVENTIONS.items())[:2]:
        # For one state the prior has no query dependency. Detach therefore
        # cuts just the temporal edge without removing any current input.
        fit(p,y,w,schedule,path/arm,CORE,FROZEN,sig,mode=mode)
        print(tag,arm,"fitted",flush=True)
    for scope,r,x,bank,sel,links in views:
        source=stamp if scope.startswith("source") else data(scope)[2]
        p_,two=assemble(r,x,bank,sel,source,tag,scope)
        values=[]
        for stage in STEPS:
            ck=f"step{stage}.pt"
            for arm,mode in INTERVENTIONS.items():
                loc=prior/CORE if arm=="one_state_same_weight_reset" else path/arm
                kind="natural" if mode=="detach" else mode
                v,_,_=predict(p_,CORE,loc/ck,kind)
                output_rows(values,r.iloc[sel],arm,stage,FROZEN,v.cpu(),x["y"][sel],p_.centre.cpu())
        f=path/scope
        f.mkdir(exist_ok=True)
        pd.DataFrame(values).to_csv(f/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(f,scope=scope,identity=links,views=two,new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"one-state interventions evaluated",flush=True)
    save(path,scope=tag,fit=definition.name,updates=2*len(schedule),new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    labels=[BASE,CORE,PARALLEL]
    records=[]
    for tag in range(4) if scope.startswith("source") else ("deployment",):
        loc=MAIN/str(FROZEN)/str(tag)/scope
        d=read(loc,"physical_leads.csv.gz")
        records.append(d[d.arm.isin(labels)])
        records.append(read(OUT/str(FROZEN)/str(tag)/scope,"physical_leads.csv.gz"))
    files=book(pd.concat(records,ignore_index=True),[FROZEN])
    opts={CORE:tuple([*INTERVENTIONS,BASE,PARALLEL])}
    result=comparisons(files,pd.DataFrame(columns=KEYS),checks=opts)
    out=OUT/"scores"/scope
    out.mkdir(exist_ok=True,parents=True)
    result.to_csv(out/"paired.csv",index=False)
    save(out,scope=scope,runner=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(result.query('rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse"')[
        ["domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("source","deployment","score"),required=True)
    opt=p.parse_args()
    if opt.mode=="score":
        for case in SCOPES:
            score(case)
    else:
        setup()
        r,x,s=data("source")
        for tag in ("deployment",) if opt.mode=="deployment" else range(4):
            run(r,x,s,tag)
