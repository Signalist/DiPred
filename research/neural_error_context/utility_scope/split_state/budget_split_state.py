"""Extend matched recurrent and parallel training with the same first 480 draws."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, HERE, OUT as MAIN, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from score_blend import KEYS, read
from score_split_state import SCOPES, book, comparisons
from split_state_data import FROZEN, assemble

OUT=HERE/"budget"
ARMS={"parallel_native":(480,960,1440),"four_native":(480,960)}


def run(rows,raw,stamp,tag):
    p,y,w,risk,eligible,views,parents=prepare(rows,raw,stamp,tag)
    original=MAIN/str(FROZEN)/str(tag)
    schedule=np.concatenate([draws(rows,eligible,seed) for seed in (FROZEN,201,202)])
    assert not rows.fold.iloc[schedule.ravel()].eq(tag).any()
    loc=OUT/str(FROZEN)/str(tag)
    loc.mkdir(exist_ok=True,parents=True)
    note=loc/"definition.json"
    definition=dict(protocol=digest(HERE/"BUDGET_PROTOCOL.md"),source=stamp,
                    parent=digest(original/"receipt.json"),issue=parents,sampling_seeds=[FROZEN,201,202],
                    risk=risk,scope=tag)
    if note.exists():
        recorded=json.loads(note.read_text())
        assert all(recorded[k]==v for k,v in definition.items()),note
    else:
        write(note,dict(code=digest(Path(__file__)),**definition))
    selected=np.arange(len(rows))[::max(1,len(rows)//32)][:32]
    examples=type(p)(**{k.name:getattr(p,k.name)[selected] for k in fields(p)})
    matched={}
    for arm,steps in ARMS.items():
        dest=loc/arm
        fit(p,y,w,schedule[:steps[-1]],dest,arm,FROZEN,digest(note),checkpoints=steps)
        old=torch.load(original/arm/"step480.pt",map_location="cpu",weights_only=True)
        replay=torch.load(dest/"step480.pt",map_location="cpu",weights_only=True)
        after,_,_=predict(examples,arm,dest/"step480.pt")
        before,d_before,_=predict(examples,arm,original/arm/"step480.pt")
        rms=float((after-before).square().mean().sqrt())
        delta_rms=float(d_before.square().mean().sqrt())
        torch.testing.assert_close(after,before,rtol=2e-5,atol=2e-6)
        assert rms<2e-6 and rms<.001*delta_rms
        matched[arm]=dict(forecast_rms=rms,delta_rms=delta_rms,max_param_delta=max(float((a-replay[k]).abs().max()) for k,a in old.items()),
                          key_bias_delta=float((old["attention.bias"]-replay["attention.bias"]).abs().chunk(3)[1].max()),
                          check_inputs=rows.iloc[selected].input_sha256.tolist())
        print(tag,arm,"extended",steps[-1],flush=True)
    for scope,r,x,source,sel,link in views:
        current=stamp if scope.startswith("source") else data(scope)[2]
        point,quality=assemble(r,x,source,sel,current,tag,scope)
        expected=x["y"][sel]
        records=[]
        for checkpoint in (480,960,1440):
            output_rows(records,r.iloc[sel],BASE,checkpoint,FROZEN,point.centre.cpu(),expected,point.centre.cpu())
        for arm,steps in ARMS.items():
            for step in steps:
                v,_,_=predict(point,arm,loc/arm/f"step{step}.pt")
                output_rows(records,r.iloc[sel],arm,step,FROZEN,v.cpu(),expected,point.centre.cpu())
        # Expose the actual 1440-step parallel endpoint in the common 960 comparison.
        parallel=[dict(v,arm="parallel_1440_vs_four_960",checkpoint=960) for v in records
                  if v["arm"]=="parallel_native" and v["checkpoint"]==1440]
        folder=loc/scope
        folder.mkdir(exist_ok=True)
        pd.DataFrame([*records,*parallel]).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(folder,scope=scope,inputs=link,query=quality,new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"scored",flush=True)
    save(loc,key=digest(note),scope=tag,reproduced_480=matched,runner=digest(Path(__file__)),updates=sum(s[-1] for s in ARMS.values()),
         new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    folders=range(4) if scope.startswith("source") else ("deployment",)
    data_=pd.concat([read(OUT/str(FROZEN)/str(tag)/scope,"physical_leads.csv.gz") for tag in folders],ignore_index=True)
    own=book(data_,[FROZEN])
    rules={"parallel_native":(BASE,),"four_native":(BASE,"parallel_native","parallel_1440_vs_four_960")}
    d=comparisons(own,pd.DataFrame(columns=KEYS),checks=rules)
    path=OUT/"scores"/scope
    path.mkdir(exist_ok=True,parents=True)
    d.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,mode="paired_budget",new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    print(d.query('rate=="pooled" and seed=="mean_seed" and metric=="mse"')[
        ["domain","checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("source","deployment","score"),required=True)
    a=p.parse_args()
    if a.mode=="score":
        for x in SCOPES:
            score(x)
    else:
        setup()
        r,x,s=data("source")
        for k in ("deployment",) if a.mode=="deployment" else range(4):
            run(r,x,s,k)
