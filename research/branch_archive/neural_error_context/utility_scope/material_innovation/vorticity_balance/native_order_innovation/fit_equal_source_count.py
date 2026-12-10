"""Increase the number of training group labels while matching the number of original files."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from coverage_directions import coverage_splits
from fit_excitation_coverage import STEPS,extended
from fit_larger_sources import OUT as LARGER,older,paired_source
from fit_native_order import ROOT
from fit_operator import predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from probe_repeatability import PANEL_NAMES,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_orthogonal_confidence import comparisons


OUT=ROOT/"equal_count"
SEED=42


def selected(rows,count,seed):
    by_group=rows.groupby("group").file.unique()
    random=np.random.default_rng(seed)
    groups=list(random.permutation(by_group.index))
    order=[list(random.permutation(sorted(by_group[g]))) for g in groups]
    names=[x[i] for i in range(max(map(len,order))) for x in order if i<len(x)][:count]
    assert len(names)==count==len(set(names))
    return set(names)


def main():
    panels,enc,identity=load_panels()
    added,archive=older()
    available=extended(enc[0],enc[3],("c","y"),("features",))
    OUT.mkdir(parents=True,exist_ok=True)
    original=LARGER/str(SEED)
    lock=OUT/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"EQUAL_COUNT_PROTOCOL.md"),identity=identity,source=archive,
               comparison=sha_file(original/"receipt.json"),seed=SEED,steps=list(STEPS))
    if lock.is_file():
        assert read_json(lock)==spec
    else:
        write(lock,spec)
    fits,results,picks={},[],[]
    for fold,held in enumerate(FOLDS):
        _,(existing,_)=coverage_splits(panels,enc,held)
        a=paired_source(available,set(existing["rows"].actual_file),held)
        b=paired_source(added,set(added["rows"].file),held)
        both=extended(a,b,("c","y"),("features",))
        count=a["rows"].file.nunique()
        tags=selected(both["rows"],count,SEED+fold)
        matched=paired_source(both,tags,held)
        assert len(matched["rows"])==len(a["rows"]) and not set(matched["rows"].group)&set(held)
        picks.append(matched["rows"][["file","group","boundary","rate"]].assign(fold=fold))
        draws=schedule(matched,list(range(len(matched["rows"]))),SEED+fold)
        folder=OUT/str(fold)
        train_model(matched,"solve_blank",SEED,draws,folder,sha_file(lock),False)
        fits[str(fold)]=sha_file(folder/"receipt.json")
        for step in STEPS:
            model=restore(folder,step,False)
            for scope,p,e in zip(PANEL_NAMES,panels,enc):
                _,j=fold_arrays(p["rows"].to_dict("records"),held)
                assert not tags&set(p["rows"].iloc[j].file)
                forecast=predict(model,e,j,"solve_blank")
                results.extend(dict(z,scope=scope) for z in readouts(inputs(p,j),forecast,"equal_count",step,SEED,"numerical",fold))
        print(fold,count,len(set(matched["rows"].group)),"original count matched",flush=True)
    p=pd.DataFrame(results)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(original,"physical_leads.csv.gz")),ignore_index=True)
    p.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(picks,ignore_index=True).to_csv(OUT/"roster.csv",index=False)
    controls=("current_blank","expanded_blank","full_ensemble","source_history")
    contrasts=comparisons(p,[("equal_count",b) for b in controls])
    contrasts.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(lock),fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in OUT.iterdir() if f.is_file() and f.name!="receipt.json"}))
    cols=["scope","reference","effect_pct","file_lo","file_hi"]
    print(contrasts.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")[cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
