"""Refit the conditional field with a true history twin or raw Native directions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_anchor import contexts_deploy, contexts_source, packet
from fit_blend import constants, draws, STEPS
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from fit_second_query import matched, scope_second
from issue_anchor import data
from kinematics_data import digest
from train_scalar import ANCHOR, FROZEN, HERE, OUT as MAIN, field_prediction, frozen_point, train

OUT=HERE/"substitutes"
ARMS=("history_twin_direction","raw_native_direction")


def variants(raw,book,original,twin):
    assert torch.equal(twin["h"],book["h"])
    sources=(twin,dict(h=book["h"],s=raw["native"]))
    for arm,other in zip(ARMS,sources):
        sample,*_,fallback=matched(book,other)
        yield arm,replace(original,full=packet(raw,sample).full),int(fallback.gt(0).sum())


def run(rows, raw, stamp, tag):
    root=OUT/str(FROZEN)/str(tag)
    root.mkdir(exist_ok=True,parents=True)
    parent=ANCHOR/str(FROZEN)/str(tag)
    released=tag=="deployment"
    main=MAIN/str(FROZEN)/str(tag)
    book, origins, cases=(contexts_deploy(rows,raw,stamp) if released else contexts_source(rows,raw,stamp,tag))
    chosen=np.arange(len(rows)) if released else np.flatnonzero(rows.fold.ne(tag))
    twin,second=scope_second(rows,stamp,tag,"source_balanced")
    p=frozen_point(raw,book,parent)
    target=raw["y"].cuda()
    weight,risk=constants(rows,p,target,chosen)
    schedule=draws(rows,chosen,FROZEN)
    trusted(parent,"draws.csv.gz")
    assert np.array_equal(schedule,pd.read_csv(parent/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    definition=root/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),fixed=digest(main/"receipt.json"),seed=FROZEN,scope=tag,
                          protocol=digest(HERE/"SUBSTITUTE_PROTOCOL.md"),inputs=origins,history_twin=second,source=stamp,scale=risk))
    for arm,q,n in variants(raw,book,p,twin):
        train(q,target,weight,schedule,root/arm,"native_signed",FROZEN,digest(definition))
        print(tag,arm,"fitted",n,flush=True)
    for scope,r,features,fields,idx,ident in cases:
        signature=data(scope)[2] if released else stamp
        second,link=scope_second(r,signature,tag,scope)
        base=p if scope=="source_balanced" else frozen_point(features,fields,parent)
        scores, fallback=[],{}
        for arm,q,n in variants(features,fields,base,second):
            fallback[arm]=n
            for checkpoint in STEPS:
                out=field_prediction(q,idx,"native_signed",root/arm/f"step{checkpoint}.pt")
                output_rows(scores,r.iloc[idx],arm,checkpoint,FROZEN,out.cpu(),features["y"][idx],base.centre[idx].cpu())
        folder=root/scope
        folder.mkdir(exist_ok=True)
        pd.DataFrame(scores).to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(folder,scope=scope,actual=ident,true_history_pair=link,fallback_windows=fallback,
             new_native_denoises=0,new_confirmation_opened=0)
        print(tag,scope,"scored",flush=True)
    save(root,fold=tag,definition=digest(definition),updates=len(schedule)*len(ARMS),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deploy",action="store_true")
    a=p.parse_args()
    setup()
    r,x,s=data("source")
    for t in ("deployment",) if a.deploy else range(4):
        run(r,x,s,t)
