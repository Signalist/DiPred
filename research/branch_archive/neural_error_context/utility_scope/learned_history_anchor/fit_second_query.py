"""Refit the free update with two real history forecasts and exact size controls."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_anchor import OUT as ANCHOR_FIT, contexts_deploy, contexts_source, from_bundles, packet
from fit_blend import STEPS, constants, draws, fit_one, score_one
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from issue_anchor import HERE, data
from kinematics_data import digest

OUT=HERE/"query_controls"
ARMS=("history_pair_free","scaled_history_pair_free","history_pair_scalar","native_free_motion","native_free_unsigned")


def scope_second(rows,stamp,tag,scope):
    if scope in ("development","simulation"):
        branches=[("second_"+scope,None)]
    elif tag=="deployment":
        branches=[(f"second_released_{k}",k) for k in range(4)]
    else:
        branches=[("second_pair_%d_%d"%tuple(sorted((tag,k))),k) for k in range(4) if tag!=k]
        j=(tag+1)%4
        key=("second_pair_%d_%d"%tuple(sorted((tag,j))) if scope=="source_balanced" else f"second_released_{tag}")
        branches.append((key,tag))
    return from_bundles(rows,stamp,branches)


@torch.no_grad()
def matched(orig,twin):
    delta=twin["s"]-twin["h"]
    source=orig["s"]-orig["h"]
    d=delta.double().square().sum((1,3,4),keepdim=True).sqrt()
    target=source.double().square().sum((1,3,4),keepdim=True).sqrt()
    # Fallback directions are fixed and independent of the actual Native velocity angle.
    unit=torch.zeros_like(delta)
    unit[:,0]=1/(delta.shape[-2]*delta.shape[-1])**.5
    direction=torch.where(d>1e-10,delta.double()/d.clamp_min(1e-10),unit.double())
    q=(direction*target).float()
    torch.testing.assert_close(q.double().square().sum((1,3,4),keepdim=True).sqrt(),target,rtol=3e-6,atol=1e-8)
    return dict(h=twin["h"],s=twin["h"]+q),d.flatten(1).mean(1),target.flatten(1).mean(1),(d<=1e-10).flatten(1).double().mean(1)


def choices(raw,orig,twin):
    assert torch.equal(twin["h"],orig["h"])
    pure=packet(raw,twin)
    p=packet(raw,orig)
    same_scale,own,scale,zero=matched(orig,twin)
    energy=packet(raw,same_scale)
    candidates={"history_pair_free":(replace(pure,axis=torch.zeros_like(pure.axis)),"signed"),
                "scaled_history_pair_free":(replace(energy,axis=torch.zeros_like(energy.axis)),"signed"),
                "history_pair_scalar":(pure,"scalar"),
                "native_free_motion":(replace(p,axis=torch.zeros_like(p.axis)),"motion"),
                "native_free_unsigned":(replace(p,axis=torch.zeros_like(p.axis),signed=p.signed.abs()),"signed")}
    return p,candidates,dict(second_history_direction_energy=own.numpy(),actual_direction_energy=scale.numpy(),
                             zero_second_direction=zero.numpy())


def run(seed,tag,rows,raw,stamp):
    nested=tag!="deployment"
    original,_,views=(contexts_source(rows,raw,stamp,tag) if nested else contexts_deploy(rows,raw,stamp))
    history,parents=scope_second(rows,stamp,tag,"source_balanced")
    p,variants,_=choices(raw,original,history)
    selected=np.flatnonzero(rows.fold.ne(tag)) if nested else np.arange(len(rows))
    y=raw["y"].cuda()
    w,risk=constants(rows,p,y,selected)
    draw=draws(rows,selected,seed)
    parent=ANCHOR_FIT/str(seed)/str(tag)
    trusted(parent,"draws.csv.gz")
    assert np.array_equal(draw,pd.read_csv(parent/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    root=OUT/str(seed)/str(tag)
    root.mkdir(exist_ok=True,parents=True)
    definition=root/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"TWO_HISTORY_PROTOCOL.md"),
                         fit_seed=seed,fold=tag,comparison=digest(parent/"receipt.json"),
                         source=stamp,second_fields=parents,source_risk=risk))
    fitted={}
    for arm,(q,kind) in variants.items():
        folder=root/arm
        fit_one(folder,q,y,w,draw,kind,seed,digest(definition))
        fitted[arm]=digest(folder/"receipt.json")
        print(seed,tag,arm,"fitted",flush=True)
    for scope,r,x,book,ids,identity in views:
        source_stamp=stamp if scope.startswith("source") else data(scope)[2]
        other,ref=scope_second(r,source_stamp,tag,scope)
        _,actual,diag=choices(x,book,other)
        target=y if nested else x["y"].cuda()
        values,actions=[],[]
        for stage in STEPS:
            for arm,(q,kind) in actual.items():
                f,g=[],[]
                score_one(f,g,r,q,target,ids,kind,stage,seed,root/arm)
                values.extend({**h,"arm":arm} for h in f)
                actions.extend(h.assign(arm=arm) for h in g)
            z=.5*(book["h"][ids]+other["s"][ids])
            output_rows(values,r.iloc[ids],"equal_two_history",stage,seed,z,x["y"][ids],book["h"][ids])
        dest=root/scope
        dest.mkdir(exist_ok=True)
        pd.DataFrame(values).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(actions,ignore_index=True).to_csv(dest/"actions.csv.gz",index=False,compression=GZIP)
        audit=r[["domain","panel","file","rate","origin","input_sha256"]].assign(**diag)
        audit.iloc[ids].to_csv(dest/"direction_energy.csv.gz",index=False,compression=GZIP)
        save(dest,scope=scope,seed=seed,second_fields=ref,fold=tag,actual_fields=identity,
             new_native_denoises=0,new_confirmation_opened=0)
    save(root,definition=digest(definition),fits=fitted,updates=len(ARMS)*len(draw),seed=seed,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",nargs="+",choices=(42,7,109),type=int,default=[42])
    a.add_argument("--deploy",action="store_true")
    opt=a.parse_args()
    setup()
    rows,raw,stamp=data("source")
    for seed in opt.seeds:
        for fold in ("deployment",) if opt.deploy else range(4):
            run(seed,fold,rows,raw,stamp)
