"""Matched refits of Native query order, query removal, and observed support pairing."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_directions import coverage_splits
from fit_excitation_coverage import STEPS,extended
from fit_larger_sources import OUT as LARGER,older,paired_source
from fit_operator import predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"controls"
CONTROLS=(
    ("reverse_blank","reverse","solve_blank"),
    ("reverse_signed","reverse","solve_aligned"),
    ("history_blank","history","solve_blank"),
    ("history_signed","history","solve_aligned"),
    ("ordered_shift","ordered","solve_mismatch"),
)


def modify(bundle,mode):
    if mode=="ordered":
        return bundle
    a,b,q,d=bundle["features"]
    z=d.clone()
    source=d[:,8:10]
    z[:,8:10]=source.flip(2) if mode=="reverse" else torch.zeros_like(source)
    assert torch.equal(d[:,:8],z[:,:8]) and torch.equal(d[:,10:],z[:,10:])
    return dict(bundle,features=(a,b,q,z))


def fold_bundle(panels,encoded,addition,held):
    _,(prior,_)=coverage_splits(panels,encoded,held)
    endpoints=extended(encoded[0],encoded[3],("c","y"),("features",))
    a=paired_source(endpoints,set(prior["rows"].actual_file),held)
    b=paired_source(addition,set(addition["rows"].file),held)
    return extended(a,b,("c","y"),("features",))


def run(seed):
    panels,encoded,identity=load_panels()
    addition,extra=older()
    earlier=LARGER/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),data=identity,extra=extra,
              baseline=sha_file(earlier/"receipt.json"),seed=seed,steps=list(STEPS),controls=[list(v) for v in CONTROLS])
    if lock.is_file():
        assert read_json(lock)==spec
    else:
        write(lock,spec)
    sources,rows,models=[],[],{}
    variants={mode:tuple(modify(p,mode) for p in encoded) for mode in ("ordered","reverse","history")}
    for fold,held in enumerate(FOLDS):
        fit=fold_bundle(panels,encoded,addition,held)
        assert not set(fit["rows"].group)&set(held)
        draw=schedule(fit,list(range(len(fit["rows"]))),seed+fold)
        before=read_json(earlier/"receipt.json")
        for name in ("expanded_blank","expanded_signed"):
            key=f"{fold}/{name}"
            assert sha_file(earlier/key/"receipt.json")==before["fits"][key]
            assert read_json(earlier/key/"order.json")==draw
        sources.append(fit["rows"][["file","group","rate","boundary"]].assign(fold=fold))
        windows={}
        for scope,p in zip(PANEL_NAMES,panels):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert set(fit["rows"].file).isdisjoint(p["rows"].iloc[j].file)
            windows[scope]=(inputs(p,j),j)
        for name,query,support in CONTROLS:
            loc=dest/str(fold)/name
            train_model(modify(fit,query),support,seed,draw,loc,sha_file(lock),False)
            models[f"{fold}/{name}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                model=restore(loc,step,False)
                for scope,p in zip(PANEL_NAMES,variants[query]):
                    meta,j=windows[scope]
                    prediction=predict(model,p,j,support)
                    rows.extend(dict(r,scope=scope) for r in readouts(meta,prediction,name,step,seed,"numerical",fold))
            print(seed,fold,name,"complete",flush=True)
    p=pd.DataFrame(rows)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((checked(earlier,"physical_leads.csv.gz"),p),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(sources,ignore_index=True).to_csv(dest/"source.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(lock),fits=models,updates=len(models)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(parser.parse_args().seed)
