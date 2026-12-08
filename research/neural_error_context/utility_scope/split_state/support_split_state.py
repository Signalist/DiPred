"""Isolate the signed observed initializer at the best scoped one-state head."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from audit_coverage import write
from fit_blend import STEPS, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save
from fit_split_state import HERE, BASE, OUT as MAIN, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, read
from score_split_state import SCOPES, book, comparisons
from split_state_data import FROZEN, assemble

OUT=HERE/"observed_support"
ARMS=("one_motion_support","one_unsigned_support")
MAIN_HEAD="one_native"


def substitute(p,raw,sel,arm):
    source=raw["signed"][sel].cuda()
    motion=raw["motion"][sel].cuda()
    torch.testing.assert_close(source.norm(dim=1),motion.norm(dim=1),rtol=4e-6,atol=1e-6)
    signed=(source/p.scale).asinh().flatten(1,2)
    torch.testing.assert_close(signed,p.initial[:,-8:],rtol=1e-6,atol=2e-7)
    support=(motion/p.scale).asinh().flatten(1,2) if arm=="one_motion_support" else signed.abs()
    return replace(p,initial=torch.cat((p.initial[:,:-8],support),dim=1))


def run(r,raw,stamp,tag):
    p,y,w,_,eligible,views,parents=prepare(r,raw,stamp,tag)
    schedule=draws(r,eligible,FROZEN)
    assert not r.fold.iloc[schedule.ravel()].eq(tag).any()
    path=OUT/str(FROZEN)/str(tag)
    path.mkdir(exist_ok=True,parents=True)
    form=path/"definition.json"
    write(form,dict(code=digest(Path(__file__)),scope=tag,source=stamp,selected_inputs=parents,
                    relation=digest(MAIN/str(FROZEN)/str(tag)/"receipt.json"),seed=FROZEN,
                    changed_field="initializer_backtest_only"))
    for arm in ARMS:
        z=substitute(p,raw,slice(None),arm)
        fit(z,y,w,schedule,path/arm,MAIN_HEAD,FROZEN,digest(form))
        print(tag,arm,"fitted",flush=True)
    for scope,roster,data_,source,idx,links in views:
        stamp_=stamp if scope.startswith("source") else data(scope)[2]
        actual,references=assemble(roster,data_,source,idx,stamp_,tag,scope)
        rows=[]
        for arm in ARMS:
            x=substitute(actual,data_,idx,arm)
            for step in STEPS:
                v,_,_=predict(x,MAIN_HEAD,path/arm/f"step{step}.pt")
                output_rows(rows,roster.iloc[idx],arm,step,FROZEN,v.cpu(),data_["y"][idx],actual.centre.cpu())
        b=path/scope
        b.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(b/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(b,scope=scope,views=links,baseline=references,new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"initializer support scored",flush=True)
    save(path,definition=digest(form),updates=len(schedule)*len(ARMS),scope=tag,new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    vals=[]
    for tag in range(4) if scope.startswith("source") else ("deployment",):
        a=read(MAIN/"42"/str(tag)/scope,"physical_leads.csv.gz")
        vals.append(a[a.arm.isin((BASE,MAIN_HEAD))])
        vals.append(read(OUT/"42"/str(tag)/scope,"physical_leads.csv.gz"))
    f=book(pd.concat(vals,ignore_index=True),[FROZEN])
    q=comparisons(f,pd.DataFrame(columns=KEYS),checks={MAIN_HEAD:(BASE,*ARMS)})
    folder=OUT/"scores"/scope
    folder.mkdir(exist_ok=True,parents=True)
    q.to_csv(folder/"paired.csv",index=False)
    save(folder,scope=scope,runner=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope)
    print(q.query('rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse"')[
        ["domain","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("source","deployment","score"),required=True)
    opt=p.parse_args()
    if opt.mode=="score":
        for x in SCOPES:
            score(x)
    else:
        setup()
        r,x,s=data("source")
        for tag in ("deployment",) if opt.mode=="deployment" else range(4):
            run(r,x,s,tag)
