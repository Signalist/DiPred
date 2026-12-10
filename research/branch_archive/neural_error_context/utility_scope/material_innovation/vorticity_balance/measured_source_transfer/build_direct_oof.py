"""Issue group-held fitted direct forecasts for measured-state training."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_expanded_anchor import grouped_split
from fit_measured_scope import OUT as PREVIOUS, combine, design, load, part
import fit_operator
from fit_operator import predict, restore
from fit_signed_state import schedule
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "direct_oof"
SEED = 42


def data_source():
    panels, original, added, zero, identity = load()
    helper = Support()
    expanded = torch.stack((panels["measured_expanded"]["refs"]["measured_mean"],zero),dim=1)
    design(panels["measured_original"],original,helper)
    design(panels["source_new"],added,helper)
    design(panels["measured_expanded"],[expanded]*3,helper)
    groups = (*FOLDS, tuple(sorted({int(g) for g in panels["measured_expanded"]["rows"].group})))
    return panels,groups,identity


def fold_data(panels, held, fold):
    old, new = panels["measured_original"],panels["source_new"]
    a,j=fold_arrays(old["rows"].to_dict("records"),held)
    b,_=fold_arrays(new["rows"].to_dict("records"),held)
    f=fold if fold<len(FOLDS) else 0
    source=combine(part(old,a,f),part(new,b,f))
    if fold<len(FOLDS):
        return source, old, part(old,j,f), j, "measured_original"
    expanded=panels["measured_expanded"]
    rows=list(range(len(expanded["x"])))
    return source,expanded,part(expanded,rows,f),rows,"measured_expanded"


def main():
    panels, groups, identity = data_source()
    proven = PREVIOUS/str(SEED)
    original = read_json(proven/"receipt.json")
    roster = checked(proven,"source_roster.csv")
    OUT.mkdir(parents=True,exist_ok=True)
    note=OUT/"definition.json"
    definition=dict(code=sha_file(__file__), trainer=sha_file(fit_operator.__file__),
                    protocol=sha_file(ROOT/"MEASURED_STATE_PROTOCOL.md"), archives=identity,
                    seed=SEED, groups=[list(g) for g in groups], source_direct=sha_file(proven/"receipt.json"),
                    new_native_denoises=0)
    if note.exists():
        assert read_json(note)==definition
    else:
        write(note,definition)
    stamp=sha_file(note)
    path=CACHE/f"dipred-measured-direct-oof-{stamp[:20]}.pt"
    if (OUT/"receipt.json").exists() and path.exists():
        assert read_json(OUT/"receipt.json")["pack_sha256"]==sha_file(path)
        return
    stages,all_fits,split_rows=[],{},[]
    fit_operator.STEPS=(160,480)
    for fold,held in enumerate(groups):
        source, _, target, _, scope=fold_data(panels,held,fold)
        keys=["file","group","boundary","rate"]
        assert source["rows"][keys].reset_index(drop=True).equals(
            roster[roster.fold.eq(fold)&roster.pool.eq("wide")][keys].reset_index(drop=True))
        split=grouped_split(source["rows"])
        assert set(split).isdisjoint(held)
        tags=source["rows"].group.map(split).to_numpy()
        out=torch.empty_like(source["c"], device="cpu")
        for inner in range(3):
            train=np.flatnonzero(tags!=inner).tolist()
            verify=np.flatnonzero(tags==inner).tolist()
            assert set(source["rows"].iloc[train].group).isdisjoint(source["rows"].iloc[verify].group)
            draws=schedule(source,train,SEED+fold)
            key=f"{fold}/{inner}"
            folder=OUT/key
            fit_operator.train_model(source,"solve_blank",SEED,draws,folder,stamp,False)
            all_fits[key]=sha_file(folder/"receipt.json")
            point=restore(folder,480)
            out[verify]=predict(point,source,verify,"solve_blank")
            print(fold,inner,"source-held direct issued",flush=True)
        assert out.isfinite().all()
        key=f"{fold}/expanded_blank"
        settled=proven/key
        assert sha_file(settled/"receipt.json")==original["fits"][key]
        actual=predict(restore(settled,480),target,list(range(len(target["rows"]))),"solve_blank")
        stages.append(dict(source=source["rows"][keys].to_dict("records"),source_issue=out,
                           outer=target["rows"][keys].to_dict("records"),outer_issue=actual,scope=scope))
        split_rows.append(pd.DataFrame(dict(fold=fold,group=list(split),inner=list(split.values()))))
    file=OUT/"nested_groups.csv"
    pd.concat(split_rows,ignore_index=True).to_csv(file,index=False)
    save(dict(definition=stamp, folds=stages),path)
    write(OUT/"receipt.json",dict(definition=stamp,models=all_fits,pack=path.name,pack_sha256=sha_file(path),
          no_stored_future_targets=True,updates=len(all_fits)*480,new_confirmation_opened=0,new_native_denoises=0,
          products={file.name:sha_file(file)}))


if __name__=="__main__":
    main()
