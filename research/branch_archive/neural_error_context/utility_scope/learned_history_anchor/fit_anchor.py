"""Fit current-window residual heads on a fixed already learned history point."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_state_model import build
from fit_blend import SEEDS, STEPS, constants, draws, fit_one, score_one
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from kinematics_data import digest

from issue_anchor import HERE, PREVIOUS, SEED, data, load_bundle

OUT=HERE/"fit"
PRIMARY="native_state"
ARMS=(PRIMARY,"observation_query","observation_only","matched_motion","native_free","scalar_mix")
BASELINES=("history_learned","prior_signed","native_staged","fixed_old_blend","equal_learned",
           "source_constant","source_lead","released_constant")


def from_bundles(rows,stamp,names):
    result={k:torch.empty((len(rows),2,20,32,64)) for k in ("h","s")}
    done=np.zeros(len(rows),dtype=bool)
    marks={}
    for name, keep_fold in names:
        value,ref=load_bundle(name,stamp)
        index=value["ids"].numpy()
        mask=np.ones(len(index),dtype=bool) if keep_fold is None else rows.fold.iloc[index].eq(keep_fold).to_numpy()
        ids=index[mask]
        assert len(ids) and not done[ids].any()
        done[ids]=True
        for k in result:
            result[k][ids]=value[k][mask]
        marks[name] = ref
    assert done.all()
    return result,marks


def packet(raw,released):
    used={k:raw[k] for k in ("x","signed","motion","rate")}
    used.update(h=released["h"],n=released["s"])
    p=build(used)
    # The direction keeps the previous head's initialization but spans coefficient [-1, 1].
    return replace(p,centre=p.history,axis=2*p.axis)


def variants(p,arm):
    if arm=="observation_query":
        return p,"observations"
    if arm in ("observation_only","native_free"):
        kind="observations" if arm=="observation_only" else "signed"
        return replace(p,axis=torch.zeros_like(p.axis)),kind
    return p,{"native_state":"signed","matched_motion":"motion","scalar_mix":"scalar"}[arm]


def coefficients(rows,fields,y,training,risk):
    a,b=(fields[k][training] for k in ("h","s"))
    error=y[training]-a
    difference=b-a
    sizes=rows.iloc[training].groupby(["domain","file"]).file.transform("size").to_numpy()
    groups=rows.iloc[training].groupby("domain").file.transform("nunique").to_numpy()
    weight=error.new_tensor(1/(sizes*groups*rows.iloc[training].domain.map(risk).to_numpy()))
    lhs=torch.einsum("b,bt->t",weight,(error*difference).mean((1,3,4)))
    rhs=torch.einsum("b,bt->t",weight,difference.square().mean((1,3,4)))
    return dict(constant=float((lhs.sum()/rhs.sum().clamp_min(1e-20)).clamp(0.,1.)),
                lead=(lhs/rhs.clamp_min(1e-20)).clamp(0.,1.).tolist())


def references(output,rows,raw,book,idx,stage,seed,scales):
    H,S=(book[k][idx] for k in ("h","s"))
    old_h,old_n,y=(raw[k][idx] for k in ("h","n","y"))
    refs=dict(history_learned=H,prior_signed=S,native_staged=old_n,fixed_old_blend=.5*(old_h+old_n),
              equal_learned=.5*(H+S),source_constant=H+scales["constant"]*(S-H),
              source_lead=H+torch.as_tensor(scales["lead"],dtype=H.dtype)[None,None,:,None,None]*(S-H),
              released_constant=H+scales["released"]*(S-H))
    for k,field in refs.items():
        output_rows(output,rows.iloc[idx],k,stage,seed,field,y,H)


def contexts_source(rows,raw,stamp,outer):
    other=tuple(k for k in range(4) if k!=outer)
    names=[("pair_%d_%d"%tuple(sorted((outer,k))),k) for k in other]
    nearest=(outer+1)%4
    partner="pair_%d_%d"%tuple(sorted((outer,nearest)))
    train_book,parents=from_bundles(rows,stamp,[*names,(partner,outer)])
    released,others=from_bundles(rows,stamp,[*names,(f"released_{outer}",outer)])
    ids=np.flatnonzero(rows.fold.eq(outer))
    return train_book,parents,[("source_balanced",rows,raw,train_book,ids,parents),
                               ("source_released",rows,raw,released,ids,others)]


def contexts_deploy(rows,raw,stamp):
    train_book,parents=from_bundles(rows,stamp,[(f"released_{i}",i) for i in range(4)])
    out=[]
    for kind in ("development","simulation"):
        rs,cases,receipt=data(kind)
        book,identity=from_bundles(rs,receipt,[(kind,None)])
        out.append((kind,rs,cases,book,np.arange(len(rs)),identity))
    return train_book,parents,out


def run(seed,tag,rows,raw,stamp,arms):
    source=tag!="deployment"
    if source:
        train_book,parents,views=contexts_source(rows,raw,stamp,tag)
        train=np.flatnonzero(rows.fold.ne(tag))
    else:
        train_book,parents,views=contexts_deploy(rows,raw,stamp)
        train=np.arange(len(rows))
    p=packet(raw,train_book)
    y=raw["y"].cuda()
    draw=draws(rows,train,seed)
    if source:
        assert not rows.fold.iloc[draw.flatten()].eq(tag).any()
    w,risk=constants(rows,p,y,train)
    mix=coefficients(rows,train_book,raw["y"],train,risk)
    weights_file=PREVIOUS/"diversity"/"source_projected_weights.json"
    # This previously fitted constant is a development comparator only. In nested source it would see held labels.
    mix["released"]=(mix["constant"] if source else
                     json.loads(weights_file.read_text())[str(SEED)]["mix_native_signed"])
    root=OUT/str(seed)/str(tag)
    root.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(dict(step=np.repeat(np.arange(1,len(draw)+1),8),source_index=draw.flatten())).to_csv(
        root/"draws.csv.gz",index=False,compression=GZIP)
    definition=root/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),seed=seed,fold=tag,
                          published_fields=parents,packed_source=stamp,mixtures=mix,source_risk=risk,
                          draw=digest(root/"draws.csv.gz"),frozen_anchor="history_learned"))
    checked={}
    for arm in arms:
        variant,style=variants(p,arm)
        place=root/arm
        fit_one(place,variant,y,w,draw,style,seed,digest(definition))
        checked[arm]=digest(place/"receipt.json")
        print(seed,tag,arm,"fitted",flush=True)
    for scope,r,features,book,selected,identity in views:
        actual=p if scope=="source_balanced" else packet(features,book)
        target=y if scope.startswith("source") else features["y"].cuda()
        values,splits=[],[]
        for step in STEPS:
            for arm in arms:
                a,style=variants(actual,arm)
                v,s=[],[]
                score_one(v,s,r,a,target,selected,style,step,seed,root/arm)
                values.extend({**k,"arm":arm} for k in v)
                splits.extend(q.assign(arm=arm) for q in s)
            references(values,r,features,book,selected,step,seed,mix)
        lead=pd.DataFrame(values)
        assert lead.groupby(["domain","panel","input_sha256","arm","checkpoint"]).lead.nunique().eq(20).all()
        path=root/scope
        path.mkdir(exist_ok=True)
        lead.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(splits,ignore_index=True).to_csv(path/"actions.csv.gz",index=False,compression=GZIP)
        save(path,source_scope=scope,seed=seed,fold=tag,forecast_source=identity,
             new_native_denoises=0,new_confirmation_opened=0)
        print(seed,tag,scope,"scored",flush=True)
    save(root,definition=digest(definition),fits=checked,updates=len(draw)*len(arms),seed=seed,fold=tag,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    parser.add_argument("--folds",choices=(0,1,2,3),type=int,nargs="+",default=(0,1,2,3))
    parser.add_argument("--deploy",action="store_true")
    args=parser.parse_args()
    setup()
    rows,raw,stamp=data("source")
    for s in args.seeds:
        for tag in ("deployment",) if args.deploy else args.folds:
            run(s,tag,rows,raw,stamp,args.arms)
