"""Test the leading orthogonal head against matched Native query directions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_anchor import contexts_deploy, contexts_source, packet
from fit_blend import SEEDS, STEPS, constants, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from issue_anchor import data
from kinematics_data import digest
from train_scalar import ARMS as MAIN_ARMS, ANCHOR, FROZEN, HERE, OUT as MAIN, field_prediction, frozen_point, train

OUT=HERE/"query_controls"
ARMS=("native_mean_direction","native_reverse_direction","native_motion_support")
NORM_DIMS=(1,3,4)


def magnitude(v):
    return v.square().sum(NORM_DIMS,keepdim=True).sqrt()


@torch.no_grad()
def query(raw,book,p,arm):
    if arm=="native_motion_support":
        return replace(p,signed=p.motion),0
    direction=book["s"]-book["h"]
    if arm=="native_mean_direction":
        alternate=direction.mean(2,keepdim=True)
    else:
        alternate=direction.flip(2)
    target=magnitude(direction)
    norm=magnitude(alternate)
    unit=torch.zeros_like(alternate)
    unit[:,0]=1/(alternate.shape[-2]*alternate.shape[-1])**.5
    move=torch.where(norm>1e-10,alternate/norm.clamp_min(1e-10),unit)*target
    torch.testing.assert_close(magnitude(move),target,rtol=6e-6,atol=1e-7)
    new=packet(raw,dict(h=book["h"],s=book["h"]+move))
    return replace(p,full=new.full),int(((norm<=1e-10)&(target>1e-10)).sum())


def run(rows,raw,stamp,seed,tag):
    root=OUT/str(seed)/str(tag)
    root.mkdir(exist_ok=True,parents=True)
    main=MAIN/str(seed)/str(tag)
    parent=ANCHOR/str(FROZEN)/str(tag)
    if tag=="deployment":
        train_book,parents,views=contexts_deploy(rows,raw,stamp)
        train_ids=np.arange(len(rows))
    else:
        train_book,parents,views=contexts_source(rows,raw,stamp,tag)
        train_ids=np.flatnonzero(rows.fold.ne(tag))
    p=frozen_point(raw,train_book,parent)
    y=raw["y"].cuda()
    schedule=draws(rows,train_ids,seed)
    candidate=ANCHOR/str(seed)/str(tag)
    trusted(candidate,"draws.csv.gz")
    assert np.array_equal(schedule,pd.read_csv(candidate/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    w,risk=constants(rows,p,y,train_ids)
    definition=root/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"QUERY_PROTOCOL.md"),source=stamp,
                          inputs=parents,scale=risk,seed=seed,related_fit=digest(main/"receipt.json"),
                          frozen_scalar=digest(parent/"scalar_mix"/"step480.pt"),fold=tag))
    train_fallbacks={}
    for arm in ARMS:
        alternate,n=query(raw,train_book,p,arm)
        train_fallbacks[arm]=n
        train(alternate,y,w,schedule,root/arm,"native_signed",seed,digest(definition))
        print(seed,tag,arm,"fitted",flush=True)
    for scope,r,x,book,idx,links in views:
        pts=[]
        actual=p if scope=="source_balanced" else frozen_point(x,book,parent)
        fallback={}
        for arm in ARMS:
            v,n=query(x,book,actual,arm)
            fallback[arm]=n
            for step in STEPS:
                out=field_prediction(v,idx,"native_signed",root/arm/f"step{step}.pt")
                output_rows(pts,r.iloc[idx],arm,step,seed,out.cpu(),x["y"][idx],actual.centre[idx].cpu())
        path=root/scope
        path.mkdir(exist_ok=True)
        pd.DataFrame(pts).to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(path,scope=scope,seed=seed,issue_links=links,fallback_norm_frames=fallback,
             new_native_denoises=0,new_confirmation_opened=0)
        print(seed,tag,scope,"scored",flush=True)
    save(root,seed=seed,fold=tag,train_fallback_norm_frames=train_fallbacks,updates=len(schedule)*len(ARMS),
         definition=digest(definition),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy",action="store_true")
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    args=parser.parse_args()
    setup()
    r,x,s=data("source")
    for seed in args.seeds:
        for tag in ("deployment",) if args.deploy else range(4):
            run(r,x,s,seed,tag)
