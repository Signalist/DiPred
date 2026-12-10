"""Train and issue an independently seeded strictly observed second forecast."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_after_history import released
from audit_coverage import write
from blend_state_model import build
from fit_blend import constants, draws, fit_one
from fit_dynamic import setup
from fit_history_action import OUT as HISTORY, history_batch
from fit_phase import GZIP, save, trusted
from issue_anchor import HERE, data, load_bundle, write_bundle
from kinematics_data import digest

OUT=HERE/"second_history"
SECOND=7


def family(rows,raw,stamp):
    OUT.mkdir(exist_ok=True)
    normal=build(raw)
    pure=history_batch(raw)
    y=raw["y"].cuda()
    for left,right in combinations(range(4),2):
        name=f"pair_{left}_{right}"
        root=OUT/name
        root.mkdir(exist_ok=True)
        train=np.flatnonzero(~rows.fold.isin((left,right)))
        pick=np.flatnonzero(rows.fold.isin((left,right)))
        assert not rows.fold.iloc[train].isin((left,right)).any()
        schedule=draws(rows,train,SECOND)
        w,scales=constants(rows,normal,y,train)
        pd.DataFrame(dict(source_index=schedule.flatten())).to_csv(root/"draws.csv.gz",index=False,compression=GZIP)
        definition=root/"definition.json"
        write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"TWO_HISTORY_PROTOCOL.md"),
                              source=stamp,source_exclusion=[left,right],weights=scales,fit_seed=SECOND,
                              draw=digest(root/"draws.csv.gz")))
        path=root/"history"
        fit_one(path,pure,y,w,schedule,"signed",SECOND,digest(definition))
        forecast=released(pure,path,pick)
        old,_=load_bundle(name,stamp)
        assert np.array_equal(old["ids"].numpy(),pick)
        write_bundle("second_"+name,dict(h=old["h"],s=forecast),rows.iloc[pick],stamp,
                     dict(source_exclusion=[left,right],no_native=True,weights=digest(path/"step480.pt")))
        save(root,definition=digest(definition),fit=digest(path/"receipt.json"),updates=len(schedule),
             excluded=[left,right],new_native_denoises=0,new_confirmation_opened=0)
        print(name,"second history issued",flush=True)
    for fold in range(4):
        j=np.flatnonzero(rows.fold.eq(fold))
        prior=HISTORY/str(SECOND)/str(fold)
        trusted(prior,"draws.csv.gz")
        d=pd.read_csv(prior/"draws.csv.gz").source_index.to_numpy()
        assert not rows.fold.iloc[d].eq(fold).any()
        q=prior/"fit"
        label=f"released_{fold}"
        reference,_=load_bundle(label,stamp)
        assert np.array_equal(reference["ids"].numpy(),j)
        write_bundle("second_"+label,dict(h=reference["h"],s=released(pure,q,j)),rows.iloc[j],stamp,
                     dict(source_exclusion=[fold],no_native=True,weights=digest(q/"step480.pt")))
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"TWO_HISTORY_PROTOCOL.md"),seed=SECOND,updates=6*480,
         fits={k.name:digest(k/"receipt.json") for k in OUT.glob("pair_*")},
         new_native_denoises=0,new_confirmation_opened=0)


def deployment(kind,rows,raw,stamp):
    head=HISTORY/str(SECOND)/"deployment"/"fit"
    h,_=load_bundle(kind,stamp)
    selected=np.arange(len(rows))
    point=released(history_batch(raw),head,selected)
    write_bundle("second_"+kind,dict(h=h["h"],s=point),rows,stamp,
                 dict(source_scope=kind,no_native=True,weights=digest(head/"step480.pt")))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--kind",choices=("source","development","simulation"),default="source")
    args=a.parse_args()
    setup()
    torch.manual_seed(SECOND)
    rows,raw,stamp=data(args.kind)
    if args.kind=="source":
        family(rows,raw,stamp)
    else:
        deployment(args.kind,rows,raw,stamp)
