"""Separate explicit Native queries from an already Native-aware released anchor."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coverage_directions import coverage_splits
from episode_data import Support
from fit_excitation_coverage import OUT as COVERAGE,STEPS,extended,pick
from fit_operator import fit_inputs,predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from probe_repeatability import PANEL_NAMES,ROOT,load_panels
from regime_data import CENTER,HISTORY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP


OUT=ROOT/"native_contribution"
ARMS=("full_direct","history_query","strict_history_direct")


@torch.no_grad()
def view(p,mode,helper):
    refs=dict(p["refs"])
    refs["native"]=refs[HISTORY]
    if mode=="strict_history_direct":
        refs[CENTER]=refs[HISTORY]
    return fit_inputs(dict(x=p["x"],y=p["y"],rows=p["rows"].to_dict("records"),refs=refs),helper)


def positions(raw, table):
    order={(r.file,r.boundary,r.rate):i for i,r in enumerate(raw["rows"].itertuples(index=False))}
    out=[order[(r.actual_file,r.boundary,r.rate)] for r in table.itertuples(index=False)]
    assert len(set(out))==len(out)
    return out


def main(seed):
    panels,encoded,identity=load_panels()
    helper=Support()
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"NATIVE_PROTOCOL.md"),data=identity,seed=seed,
               baseline=sha_file(COVERAGE/str(seed)/"receipt.json"),arms=list(ARMS),steps=list(STEPS))
    note=dest/"definition.json"
    if note.exists():
        assert read_json(note)==stamp
    else:
        write(note,stamp)
    modified={a:tuple(view(p,a,helper) for p in panels) for a in ARMS[1:]}
    old_fit=read_json(COVERAGE/str(seed)/"receipt.json")
    receipt,rows={},[]
    for fold,held in enumerate(FOLDS):
        _,(source,_)=coverage_splits(panels,encoded,held)
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        key=f"{fold}/broad_field_blank"
        baseline=COVERAGE/str(seed)/key
        assert sha_file(baseline/"receipt.json")==old_fit["fits"][key] and read_json(baseline/"order.json")==draws
        cases={}
        for scope,p in zip(PANEL_NAMES,panels):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            meta=inputs(p,j)
            assert not set(source["rows"].actual_file)&set(p["rows"].iloc[j].file)
            cases[scope]=(meta,j)
            for name,out in p["refs"].items():
                rows.extend(dict(r,scope=scope) for r in readouts(meta,out[j],name,0,seed,"numerical",fold))
        for mode in ARMS:
            if mode=="full_direct":
                folder=baseline
                chosen=encoded
            else:
                chosen=modified[mode]
                train_data=extended(chosen[1],chosen[2],("c","y"),("features",))
                ii=positions(train_data,source["rows"])
                fit=pick(train_data,ii,source["rows"],("c","y"),("features",))
                folder=dest/str(fold)/mode
                train_model(fit,"solve_blank",seed,draws,folder,sha_file(note),False)
                receipt[f"{fold}/{mode}"]=sha_file(folder/"receipt.json")
            for step in STEPS:
                model=restore(folder,step,False)
                for scope,p in zip(PANEL_NAMES,chosen):
                    meta,j=cases[scope]
                    result=predict(model,p,j,"solve_blank")
                    rows.extend(dict(z,scope=scope) for z in readouts(meta,result,mode,step,seed,"numerical",fold))
            print(f"seed {seed} fold {fold} {mode} evaluated",flush=True)
    p=pd.DataFrame(rows)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
             ).to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=sha_file(note),fits=receipt,updates=len(receipt)*STEPS[-1],
                                   new_native_denoises=0,new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
