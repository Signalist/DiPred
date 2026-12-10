"""Change training-time scalar exposure, preserving the actual deployed scalar."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_anchor import contexts_deploy, contexts_source
from fit_blend import STEPS, constants, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from inspect_directions import predict, split_action
from issue_anchor import data
from issue_utility import OUT as BANK
from kinematics_data import digest
from train_scalar import ANCHOR, FROZEN, HERE, OUT as MAIN, field_prediction, frozen_point, input_variant, train

OUT=HERE/"crossfit_center"
ARMS=("native_signed","observed_motion")


@torch.no_grad()
def excluded_center(rows,p,selected,fold):
    training=p.centre.clone()
    provenance={}
    for k in sorted(set(rows.fold.iloc[selected])):
        sampled=selected[rows.fold.iloc[selected].to_numpy()==k]
        if fold=="deployment":
            path=ANCHOR/str(FROZEN)/str(k)
            head=path/"scalar_mix"
            forbidden=(k,)
            indices=pd.read_csv(path/"draws.csv.gz").source_index
        else:
            forbidden=tuple(sorted((fold,k)))
            path=BANK/("pair_%d_%d"%forbidden)
            head=path/"scalar_mix"
            indices=pd.read_csv(path/"draws.csv.gz").source_index
        trusted(path,"draws.csv.gz")
        assert not rows.fold.iloc[indices].isin(forbidden).any()
        training[sampled]=predict(replace(p,centre=p.history),"scalar_mix",head,sampled)
        provenance[str(k)]=dict(excluded=list(forbidden),weight=digest(head/"step480.pt"))
    return replace(p,centre=training),provenance


def run(rows,raw,stamp,fold):
    deploy=fold=="deployment"
    parent=ANCHOR/str(FROZEN)/str(fold)
    direct=MAIN/str(FROZEN)/str(fold)
    book,parents,views=contexts_deploy(rows,raw,stamp) if deploy else contexts_source(rows,raw,stamp,fold)
    old=frozen_point(raw,book,parent)
    selected=np.arange(len(rows)) if deploy else np.flatnonzero(rows.fold.ne(fold))
    y=raw["y"].cuda()
    scale,risk=constants(rows,old,y,selected)
    draw=draws(rows,selected,FROZEN)
    trusted(parent,"draws.csv.gz")
    assert np.array_equal(draw,pd.read_csv(parent/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    new,identity=excluded_center(rows,old,selected,fold)
    dest=OUT/str(FROZEN)/str(fold)
    dest.mkdir(exist_ok=True,parents=True)
    meta=rows.iloc[selected][["domain","file","fold","rate","input_sha256"]].copy()
    for name,p in (("same_labels",old),("held_labels",new)):
        meta[name]=(y[selected]-p.centre[selected]).square().mean((1,2,3,4)).cpu().numpy()
    meta.to_csv(dest/"training_risk.csv.gz",index=False,compression=GZIP)
    proto=dest/"definition.json"
    write(proto,dict(code=digest(Path(__file__)),protocol=digest(HERE/"CROSSFIT_PROTOCOL.md"),full_source=stamp,fit_inputs=parents,
                     direct_fit=digest(direct/"receipt.json"),stopped_scalar_training=identity,training_loss_scales=risk,
                     original_group=fold,seed=FROZEN))
    for a in ARMS:
        train(input_variant(new,a),y,scale,draw,dest/a,a,FROZEN,digest(proto))
        print(fold,a,"trained",flush=True)
    for scope,r,x,bank,idx,links in views:
        actual=old if scope=="source_balanced" else frozen_point(x,bank,parent)
        expected=x["y"][idx]
        points,actions=[],[]
        for arm in ARMS:
            for stage in STEPS:
                model=dest/arm/f"step{stage}.pt"
                pred=field_prediction(actual,idx,arm,model)
                published=f"crossfit_{arm}"
                output_rows(points,r.iloc[idx],published,stage,FROZEN,pred.cpu(),expected,actual.centre[idx].cpu())
                action=split_action(pred-actual.centre[idx],actual.axis[idx],expected.cuda()-actual.centre[idx])
                actions.append(r.iloc[idx][["domain","panel","file","origin","rate","input_sha256"]].assign(arm=published,
                                                                                                           checkpoint=stage,**action))
        path=dest/scope
        path.mkdir(exist_ok=True)
        pd.DataFrame(points).to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(actions,ignore_index=True).to_csv(path/"actions.csv.gz",index=False,compression=GZIP)
        save(path,scope=scope,deployment_issue=links,new_native_denoises=0,new_confirmation_opened=0)
        print(fold,scope,"scored",flush=True)
    save(dest,definition=digest(proto),updates=len(draw)*len(ARMS),seed=FROZEN,fold=fold,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deploy",action="store_true")
    args=p.parse_args()
    setup()
    r,V,s=data("source")
    for j in ("deployment",) if args.deploy else range(4):
        run(r,V,s,j)
