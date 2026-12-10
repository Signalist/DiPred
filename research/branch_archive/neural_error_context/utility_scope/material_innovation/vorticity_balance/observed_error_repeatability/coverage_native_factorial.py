"""Fill the strict-history narrow-excitation cell of the matched coverage experiment."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file,write
from coverage_directions import coverage_splits
from episode_data import Support
from fit_excitation_coverage import OUT as COVERAGE,STEPS,extended,pick
from fit_operator import predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from native_contribution import OUT as NATIVE_FITS,positions,view
from probe_repeatability import PANEL_NAMES,ROOT,load_panels
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_orthogonal_confidence import comparisons


OUT=ROOT/"coverage_native_factorial"


def main(seed):
    panels,encoded,identity=load_panels()
    direct=COVERAGE/str(seed)
    native=NATIVE_FITS/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    note=dest/"definition.json"
    stamp=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COVERAGE_FACTORIAL_PROTOCOL.md"),data=identity,seed=seed,
               direct=sha_file(direct/"receipt.json"),matched_history=sha_file(native/"receipt.json"),steps=list(STEPS))
    if note.exists():
        assert read_json(note)==stamp
    else:
        write(note,stamp)
    helper=Support()
    zero=tuple(view(p,"strict_history_direct",helper) for p in panels)
    raw=extended(zero[1],zero[2],("c","y"),("features",))
    original=read_json(direct/"receipt.json")
    fits,data={},[]
    for fold,held in enumerate(FOLDS):
        (source,_),_=coverage_splits(panels,encoded,held)
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        original_dir=direct/str(fold)/"narrow_field_blank"
        assert sha_file(original_dir/"receipt.json")==original["fits"][f"{fold}/narrow_field_blank"]
        assert read_json(original_dir/"order.json")==draws
        train=pick(raw,positions(raw,source["rows"]),source["rows"],("c","y"),("features",))
        model_dir=dest/str(fold)
        train_model(train,"solve_blank",seed,draws,model_dir,sha_file(note),False)
        fits[str(fold)]=sha_file(model_dir/"receipt.json")
        for step in STEPS:
            readers=(restore(original_dir,step,False),restore(model_dir,step,False))
            for scope,p,a,b in zip(PANEL_NAMES,panels,encoded,zero):
                _,j=fold_arrays(p["rows"].to_dict("records"),held)
                assert not set(source["rows"].actual_file)&set(p["rows"].iloc[j].file)
                meta=inputs(p,j)
                for name,model,values in zip(("full_narrow","strict_narrow"),readers,(a,b)):
                    y=predict(model,values,j,"solve_blank")
                    data.extend(dict(z,scope=scope) for z in readouts(meta,y,name,step,seed,"numerical",fold))
        print(f"seed {seed} fold {fold} strict-history narrow fit and paired forecasts complete",flush=True)
    rows=pd.DataFrame(data)
    rows=rows.assign(first=rows.mse.where(rows.lead.eq(1)),early5=rows.mse.where(rows.lead.le(5)),late5=rows.mse.where(rows.lead.ge(16)))
    before=checked(native,"physical_leads.csv.gz")
    old=before[before.arm.isin(("full_direct","strict_history_direct"))].copy()
    old["arm"]=old.arm.map({"full_direct":"full_broad","strict_history_direct":"strict_broad"})
    p=pd.concat((rows,old),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pairs=(("full_broad","full_narrow"),("strict_broad","strict_narrow"),("full_broad","strict_broad"),("full_narrow","strict_narrow"))
    table=comparisons(p,pairs)
    table.to_csv(dest/"paired.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(note),fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
                                   new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir()
                                                                       if f.is_file() and f.name!="receipt.json"}))
    cols=["scope","arm","reference","effect_pct","file_lo","file_hi"]
    print(table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")[cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
