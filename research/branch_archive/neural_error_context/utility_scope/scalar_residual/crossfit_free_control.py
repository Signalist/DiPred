"""Repeat the scalar exposure intervention with no field projection."""

from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from crossfit_center import OUT as PROJECTED, excluded_center
from fit_anchor import contexts_deploy, contexts_source
from fit_blend import STEPS, constants, draws
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from issue_anchor import data
from kinematics_data import digest
from score_blend import read, file_view
from score_scalar import SCOPES, contrasts
from train_scalar import ANCHOR, FROZEN, HERE, OUT as MAIN, field_prediction, frozen_point, input_variant, train

OUT=HERE/"crossfit_free"
NAME="crossfit_observed_free"
BASE="observed_free"


def run(rows,raw,stamp,fold):
    path=OUT/str(FROZEN)/str(fold)
    path.mkdir(exist_ok=True,parents=True)
    root=ANCHOR/str(FROZEN)/str(fold)
    main=MAIN/str(FROZEN)/str(fold)
    issue,_,views=contexts_deploy(rows,raw,stamp) if fold=="deployment" else contexts_source(rows,raw,stamp,fold)
    selected=np.arange(len(rows)) if fold=="deployment" else np.flatnonzero(rows.fold.ne(fold))
    actual=frozen_point(raw,issue,root)
    y=raw["y"].cuda()
    scale,_=constants(rows,actual,y,selected)
    p,identity=excluded_center(rows,actual,selected,fold)
    schedule=draws(rows,selected,FROZEN)
    trusted(root,"draws.csv.gz")
    assert np.array_equal(schedule,pd.read_csv(root/"draws.csv.gz").source_index.to_numpy().reshape(-1,8))
    d=path/"definition.json"
    write(d,dict(code=digest(Path(__file__)),source=stamp,kind=BASE,frozen=digest(main/"receipt.json"),
                 center_training=identity,projected_control=digest(PROJECTED/str(FROZEN)/str(fold)/"receipt.json")))
    train(input_variant(p,BASE),y,scale,schedule,path/NAME,BASE,FROZEN,digest(d))
    for scope,r,x,book,idx,link in views:
        p_eval=actual if scope=="source_balanced" else frozen_point(x,book,root)
        values=[]
        for stage in STEPS:
            result=field_prediction(p_eval,idx,BASE,path/NAME/f"step{stage}.pt")
            output_rows(values,r.iloc[idx],NAME,stage,FROZEN,result.cpu(),x["y"][idx],p_eval.centre[idx].cpu())
        loc=path/scope
        loc.mkdir(exist_ok=True)
        pd.DataFrame(values).to_csv(loc/"physical_leads.csv.gz",index=False,compression=GZIP)
        save(loc,scope=scope,inputs=link,new_native_denoises=0,new_confirmation_opened=0)
        print(fold,scope,"unprojected control scored",flush=True)
    save(path,fold=fold,updates=len(schedule),definition=digest(d),new_native_denoises=0,new_confirmation_opened=0)


def score(scope):
    arms=[]
    for folder in MAIN,OUT:
        v=[]
        for fold in range(4) if scope.startswith("source") else ("deployment",):
            place=folder/str(FROZEN)/str(fold)/scope
            v.append(read(place,"physical_leads.csv.gz"))
        arms.append(file_view(pd.concat(v,ignore_index=True)))
    old,new=arms
    d=contrasts(old.assign(seed="mean_seed"),new.drop(columns="seed"))
    d=d[(d.arm==BASE)&(d.reference==NAME)]
    path=OUT/"scores"/scope
    path.mkdir(exist_ok=True,parents=True)
    d.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,code=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    print(scope)
    print(d.query('checkpoint==480 and rate=="pooled" and metric=="mse"')[
        ["domain","panel","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    setup()
    r,x,s=data("source")
    for tag in (*range(4),"deployment"):
        run(r,x,s,tag)
    for name in SCOPES:
        score(name)
