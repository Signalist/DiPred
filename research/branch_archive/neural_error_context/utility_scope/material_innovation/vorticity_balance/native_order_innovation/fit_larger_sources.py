"""Separate additional training-original coverage from signed observation use."""
import argparse

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from archive_older_sources import ISSUE,TARGET
from coverage_directions import ROOT_OUT as DIRECTIONS,coverage_splits
from episode_data import Support
from fit_excitation_coverage import STEPS,extended,pick
from fit_native_order import ROOT
from fit_operator import fit_inputs,predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from native_contribution import OUT as NATIVE
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


OUT=ROOT/"larger"
ARMS=("current_blank","current_signed","expanded_blank","expanded_signed")
BOUNDS=(38,956)


def older():
    p=read_json(ISSUE)
    q=read_json(TARGET)
    assert q["issued"]==sha_file(ISSUE) and q["overlap"]["exact_overlap_against_evaluation"]==0
    stored=[CACHE/z["file"] for z in (p,q)]
    assert all(sha_file(f)==z["tensor"] for f,z in zip(stored,(p,q)))
    a,b=(torch.load(f,map_location="cpu",weights_only=False) for f in stored)
    assert a["rows"]==b["rows"] and "y" not in a
    inds=[i for i,r in enumerate(a["rows"]) if int(r["boundary"]) in BOUNDS]
    assert len(inds)==112
    raw=dict(x=a["x"][inds],y=b["y"][inds],refs={k:v[inds] for k,v in a["refs"].items()},rows=[a["rows"][j] for j in inds])
    build=fit_inputs(raw,Support())
    build["rows"]["group"]=build["rows"].group.astype(int)
    return build,dict(issued=sha_file(ISSUE),targets=sha_file(TARGET))


def paired_source(panel,names,held):
    q=panel["rows"]
    ids=q.index[q.file.isin(names)&q.boundary.isin(BOUNDS)&~q.group.isin(held)].to_list()
    rows=q.iloc[ids].sort_values(["group","file","boundary","rate"])
    assert len(rows) and rows.groupby(["file","rate"]).boundary.nunique().eq(2).all()
    assert rows.groupby("file").size().eq(4).all() and set(rows.boundary)==set(BOUNDS)
    return pick(panel,rows.index.to_list(),rows.reset_index(drop=True),("c","y"),("features",))


def main(seed):
    panels,encoded,identity=load_panels()
    addition,new=older()
    all_endpoints=extended(encoded[0],encoded[3],("c","y"),("features",))
    references=NATIVE/str(seed)
    strong=DIRECTIONS/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    note=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"LARGER_SOURCE_PROTOCOL.md"),data=identity,extra=new,
             native_refs=sha_file(references/"receipt.json"),strong_refs=sha_file(strong/"receipt.json"),
             seed=seed,arms=list(ARMS),steps=list(STEPS),boundaries=list(BOUNDS))
    if note.is_file():
        assert read_json(note)==cfg
    else:
        write(note,cfg)
    raw,counts,fits=[],[],{}
    for fold,held in enumerate(FOLDS):
        _,(prior,_)=coverage_splits(panels,encoded,held)
        a=paired_source(all_endpoints,set(prior["rows"].actual_file),held)
        b=paired_source(addition,set(addition["rows"].file),held)
        wide=extended(a,b,("c","y"),("features",))
        assert set(a["rows"].file).isdisjoint(b["rows"].file) and not set(wide["rows"].group)&set(held)
        candidates=(("current",a),("expanded",wide))
        cases=[]
        for scope,p,f in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert set(wide["rows"].file).isdisjoint(p["rows"].iloc[j].file)
            cases.append((scope,inputs(p,j),j,f))
        for arm,source in candidates:
            draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
            counts.append(source["rows"][["file","boundary","rate","group"]].assign(pool=arm,fold=fold))
            for style,label in (("solve_blank","blank"),("solve_aligned","signed")):
                name=f"{arm}_{label}"
                location=dest/str(fold)/name
                train_model(source,style,seed,draws,location,sha_file(note),False)
                fits[f"{fold}/{name}"]=sha_file(location/"receipt.json")
                for step in STEPS:
                    net=restore(location,step,False)
                    for scope,meta,j,encoded_query in cases:
                        y=predict(net,encoded_query,j,style)
                        raw.extend(dict(z,scope=scope) for z in readouts(meta,y,name,step,seed,"numerical",fold))
                print(seed,fold,name,"complete",flush=True)
    result=pd.DataFrame(raw)
    result=result.assign(first=result.mse.where(result.lead.eq(1)),early5=result.mse.where(result.lead.le(5)),
                         late5=result.mse.where(result.lead.ge(16)))
    old=checked(strong,"physical_leads.csv.gz")
    result=pd.concat((result,checked(references,"physical_leads.csv.gz"),
                      old[old.arm.isin(("source_base","source_history"))].assign(checkpoint=0)),ignore_index=True)
    keys=["scope","file","boundary","rate","arm","checkpoint"]
    assert not result.duplicated(keys+["lead"]).any() and result.groupby(keys).lead.nunique().eq(20).all()
    pd.concat(counts,ignore_index=True).to_csv(dest/"source_counts.csv",index=False)
    result.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=sha_file(note),fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
