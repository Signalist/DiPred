"""Vary one loss denominator in an exactly matched mixed-source fit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import draws
from fit_dynamic import setup
from fit_mixed_piv import CONTROLLED, OUT as MIXED, STEPS, base_meta, dosage, numeric_model, subset, union, weights
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, fit, predict, prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import SPLITS, loaded_bridge
from split_state_data import assemble

HERE=Path(__file__).resolve().parent
OUT=HERE/"fits"
SEED=42
ARM="one_native"


def records(folder,label,rows,p,truth,fit_paths):
    physical=[]
    for step in STEPS:
        base=p.centre.cpu()
        output_rows(physical,rows,BASE,step,SEED,base,truth.cpu(),base)
        for arm,path in fit_paths.items():
            y,_,_=predict(p,ARM,path/f"step{step}.pt")
            output_rows(physical,rows,arm,step,SEED,y.cpu(),truth.cpu(),base)
    path=folder/label
    path.mkdir(exist_ok=True)
    frame=pd.DataFrame(physical)
    keys=["domain","panel","file","origin","rate","arm","checkpoint"]
    assert frame.groupby(keys).lead.nunique().eq(20).all()
    assert not frame.duplicated([*keys,"lead"]).any()
    frame.to_csv(path/"physical_leads.csv.gz",compression=GZIP,index=False)
    save(path,scope=label,windows=len(rows),new_native_denoises=0,new_confirmation_opened=0)
    print(folder.name,label,len(rows),flush=True)


def run(rows,raw,stamp,fold):
    source=MIXED/str(SEED)/str(fold)
    parent=trusted(source,"substitutions.csv.gz")
    p,y,scale,norms,eligible,views,parents=prepare(rows,raw,stamp,fold)
    m,q,z,_,receipt=loaded_bridge(fold)
    held=SPLITS[fold]
    included=np.flatnonzero(m.panel.eq("source_new")&~m.group.isin(held))
    original=np.concatenate([draws(rows,eligible,s) for s in (SEED,SEED+159,SEED+160)])
    mixed,picked=dosage(rows,m,included,original,SEED)
    check=pd.read_csv(source/"substitutions.csv.gz")
    assert np.array_equal(check[["measured_i","measured_j"]].to_numpy(),picked)
    assert np.array_equal(check[["numeric_i","numeric_j"]].to_numpy(),original[:,:2])
    _,old=weights(m,q,z,included)
    numeric=float(norms[CONTROLLED])
    parent_scale=source/"definition.json"
    assert parent["definition"]==digest(parent_scale)
    folder=OUT/str(fold)
    folder.mkdir(exist_ok=True,parents=True)
    note=folder/"definition.json"
    write(note,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),seed=SEED,fold=fold,
                    prior_run=digest(source/"receipt.json"),prior_measured_norm=old,common_measured_norm=numeric,
                    training_sample_weight_ratio=old/numeric,source=stamp,numeric=parents,measured=receipt))
    fit(union(p,q),torch.cat((y,z)),torch.cat((scale,z.new_full((len(m),),numeric))),mixed["full"],
        folder/"common",ARM,SEED,digest(note),checkpoints=STEPS)
    fits=dict(physical_common=folder/"common",domain_risk=source/"full"/ARM,numeric_only=numeric_model(SEED,fold,ARM))
    for scope,r,x,anchor,ids,_ in views:
        if scope!="source_released":
            continue
        probe,_=assemble(r,x,anchor,ids,stamp,fold,scope)
        records(folder,scope,r.iloc[ids],probe,x["y"][ids],fits)
    panel="measured_expanded" if fold==3 else "measured_original"
    j=np.flatnonzero(m.panel.eq(panel)&m.group.isin(held))
    records(folder,panel,base_meta(m.iloc[j]),subset(q,j),z[j],fits)
    save(folder,definition=digest(note),seed=SEED,fold=fold,updates=len(original),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folds",type=int,nargs="+",choices=range(4),default=list(range(4)))
    flags=a.parse_args()
    setup()
    rows,raw,stamp=data("source")
    for j in flags.folds:
        run(rows,raw,stamp,j)
