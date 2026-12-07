"""Issue genuine group-held learned first-frame corrections for downstream training."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE,save
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as GROUPS
import fit_operator
from fit_initial_seed import OUT as SEEDS,train,restore,prediction
from fit_measured_scope import STEPS,format_inputs
from initial_inputs import ROOT,KEYS,SEED,fields,fold,inner_draws,observed,sources
from initial_seed import features
from issue_nested_motion import OUT as MOTION
from run_innovations import read_json
from score_components import checked

OUT=ROOT/"nested_seed"
ARM="seed_signed"


def run():
    panels,groups,middle,archive=sources()
    all_x=fields((*panels.values(),middle))
    direct=read_json(MOTION/"receipt.json")
    path=CACHE/direct["cache"]
    assert sha_file(path)==direct["cache_sha256"] and not direct["future_targets_in_cache"]
    old=torch.load(path,map_location="cpu",weights_only=True)
    nested=checked(GROUPS,"nested_groups.csv")
    outside=SEEDS/"42"
    initialized=read_json(outside/"receipt.json")
    OUT.mkdir(exist_ok=True)
    spec=OUT/"definition.json"
    meta=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SEED_CROSSFIT_PROTOCOL.md"),archive=archive,
              initial=sha_file(outside/"receipt.json"),motion=sha_file(MOTION/"receipt.json"),seed=SEED)
    if not spec.exists():
        write(spec,meta)
    assert read_json(spec)==meta
    release=OUT/"receipt.json"
    if release.exists():
        known=read_json(release)
        assert known["cache_sha256"]==sha_file(CACHE/known["cache"])
        return
    provenance,receipts,collections=[],{},[]
    for k,g in enumerate(groups):
        a,b,p,_,target,ids,scope=fold(panels,g,middle,k)
        prev=old["folds"][k]
        assert prev["train_rows"]==p["rows"][KEYS].to_dict("records")
        assert prev["outer_rows"]==target["rows"][KEYS].to_dict("records")
        groups12=nested[nested.fold.eq(k)].set_index("group").inner
        r=a["rows"].group.map(groups12)
        entire=p["rows"].group.map(groups12)
        assert r.notna().all() and entire.notna().all()
        y=observed(p,all_x)
        mv=format_inputs(p,"motion")
        infer=torch.empty_like(prev["train"][:,:,0])
        for inner in (0,1,2):
            index=f"{k}/{inner}"
            source=MOTION/index
            assert sha_file(source/"receipt.json")==direct["fits"][index]
            d=fit_operator.predict(fit_operator.restore(source,480),mv,list(range(len(y))),"solve_aligned")
            verified=np.flatnonzero(entire.to_numpy()==inner).tolist()
            selected=np.flatnonzero(r.to_numpy()!=inner).tolist()
            order=inner_draws(a,b,k,selected)
            taught={v for o in order for v in o}
            assert set(verified).isdisjoint(taught)
            assert set(p["rows"].iloc[verified].group).isdisjoint(p["rows"].iloc[list(taught)].group)
            layout=features(p,y,d.cuda(),48200+k)
            into=OUT/index
            train(into,layout,d[:,:,0].cuda(),p["y"][:,:,0],order,ARM,SEED,sha_file(spec))
            receipts[index]=sha_file(into/"receipt.json")
            infer[verified]=prediction(restore(into,480),tuple(x[verified] for x in layout),ARM)
            torch.testing.assert_close(d[verified],prev["train"][verified],atol=2e-5,rtol=1e-5)
            provenance.append(dict(fold=k,inner=inner,seen_windows=len(taught),held_windows=len(verified)))
            print(k,inner,"honest initial prediction issued",flush=True)
        assert infer.isfinite().all()
        out_key=f"{k}/{ARM}"
        frozen=outside/out_key
        assert sha_file(frozen/"receipt.json")==initialized["fits"][out_key]
        actual=features(target,observed(target,all_x),prev["outer"].cuda(),27890+k)
        observed_initial=prediction(restore(frozen,480),actual,ARM)
        collections.append(dict(scope=scope,train_rows=prev["train_rows"],outer_rows=prev["outer_rows"],
                                primary_train=prev["train"],primary_outer=prev["outer"],
                                seed_train=infer,seed_outer=observed_initial))
    fold_data=OUT/"nested_trace.csv"
    pd.DataFrame(provenance).to_csv(fold_data,index=False)
    cache=CACHE/f"dipred-measured-seed-nested-{sha_file(spec)[:20]}.pt"
    save(dict(folds=collections,definition=sha_file(spec)),cache)
    write(release,dict(definition=sha_file(spec),fits=receipts,cache=cache.name,cache_sha256=sha_file(cache),
          future_targets_in_cache=False,updates=len(receipts)*STEPS[-1],new_native_denoises=0,
          new_confirmation_opened=0,products={fold_data.name:sha_file(fold_data)}))


if __name__=="__main__":
    run()
