"""Keep the expanded source originals fixed while changing the true training windows."""
import argparse

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from archive_older_sources import ISSUE,TARGET
from episode_data import Support
from fit_excitation_coverage import STEPS,extended,pick
from fit_larger_sources import OUT as LARGER
from fit_operator import fit_inputs,predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import ROOT


OUT=ROOT/"temporal_coverage"
MID_CURRENT=(300,500)
MID_OLD=(344,650)
ARMS=("middle_blank","middle_signed","mixed_blank","mixed_signed")


def old_bundles():
    i,t=read_json(ISSUE),read_json(TARGET)
    assert t["issued"]==sha_file(ISSUE) and t["overlap"]["exact_overlap_against_evaluation"]==0
    files=[CACHE/v["file"] for v in (i,t)]
    assert all(sha_file(f)==v["tensor"] for f,v in zip(files,(i,t)))
    h,y=(torch.load(f,map_location="cpu",weights_only=False) for f in files)
    assert h["rows"]==y["rows"] and "y" not in h
    p=fit_inputs(dict(h,y=y["y"]),Support())
    p["rows"]["group"]=p["rows"].group.astype(int)
    return p,dict(issue=sha_file(ISSUE),target=sha_file(TARGET))


def source_at(bundle,filenames,bounds,held):
    rows=bundle["rows"]
    q=rows[rows.file.isin(filenames)&rows.boundary.isin(bounds)&~rows.group.isin(held)].sort_values(["group","file","boundary","rate"])
    expected=4
    if not len(q):
        return pick(bundle,[],q.reset_index(drop=True),("c","y"),("features",))
    assert q.groupby("file").size().eq(expected).all() and q.groupby(["file","rate"]).boundary.nunique().eq(2).all()
    return pick(bundle,q.index.to_list(),q.reset_index(drop=True),("c","y"),("features",))


def order_bundle(bundle):
    rows=bundle["rows"].sort_values(["group","file","boundary","rate"])
    return pick(bundle,rows.index.to_list(),rows.reset_index(drop=True),("c","y"),("features",))


def draw_labels(source,draws):
    return [tuple(source["rows"].iloc[ii].file) for ii in draws]


def main(seed):
    panels,encoded,identity=load_panels()
    registered,extra=old_bundles()
    late=extended(encoded[0],encoded[3],("c","y"),("features",))
    during=extended(encoded[1],encoded[2],("c","y"),("features",))
    earlier=LARGER/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    note=dest/"definition.json"
    cfg=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TEMPORAL_COVERAGE_PROTOCOL.md"),data=identity,
             reference=sha_file(earlier/"receipt.json"),older=extra,seed=seed,steps=list(STEPS),
             current_mid=list(MID_CURRENT),old_mid=list(MID_OLD),arms=list(ARMS))
    if note.is_file():
        assert read_json(note)==cfg
    else:
        write(note,cfg)
    roster=checked(earlier,"source_counts.csv")
    models,raw,adjusted={},[],[]
    for fold,held in enumerate(FOLDS):
        names=set(roster[(roster.pool=="expanded")&roster.fold.eq(fold)].file)
        old_names=set(registered["rows"].file)&names
        current=names-old_names
        endpoint_a=source_at(late,current,(38,956),held)
        endpoint_b=source_at(registered,old_names,(38,956),held)
        # Preserve the previous exact endpoint ordering before confirming the ledger.
        endpoint=extended(endpoint_a,endpoint_b,("c","y"),("features",))
        end_draw=schedule(endpoint,list(range(len(endpoint["rows"]))),seed+fold)
        for name in ("expanded_blank","expanded_signed"):
            assert read_json(earlier/str(fold)/name/"order.json")==end_draw
        mid_a=source_at(during,current,MID_CURRENT,held)
        mid_b=source_at(registered,old_names,MID_OLD,held)
        middle=extended(mid_a,mid_b,("c","y"),("features",))
        mixed=order_bundle(extended(endpoint,middle,("c","y"),("features",)))
        panels_for_fit=(("middle",middle),("mixed",mixed))
        cases=[]
        for scope,p,f in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not names&set(p["rows"].iloc[j].file)
            cases.append((scope,inputs(p,j),j,f))
        for time,source in panels_for_fit:
            assert set(source["rows"].file)==names and not set(source["rows"].group)&set(held)
            draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
            assert draw_labels(source,draws)==draw_labels(endpoint,end_draw)
            adjusted.append(source["rows"][["file","boundary","rate","group"]].assign(scope=time,fold=fold))
            for method,branch in (("solve_blank","blank"),("solve_aligned","signed")):
                name=f"{time}_{branch}"
                sub=dest/str(fold)/name
                train_model(source,method,seed,draws,sub,sha_file(note),False)
                models[f"{fold}/{name}"]=sha_file(sub/"receipt.json")
                for step in STEPS:
                    model=restore(sub,step,False)
                    for scope,meta,j,f in cases:
                        raw.extend(dict(r,scope=scope) for r in readouts(meta,predict(model,f,j,method),name,step,seed,"numerical",fold))
                print(seed,fold,name,"same-original temporal fit complete",flush=True)
    p=pd.DataFrame(raw)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(earlier,"physical_leads.csv.gz")),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(adjusted,ignore_index=True).to_csv(dest/"temporal_source.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(note),fits=models,updates=len(models)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(cli.parse_args().seed)
