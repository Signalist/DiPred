"""Issue group-held numerical seed vectors using the archived inner direct models."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE,save
from acquire_poitiers import sha_file,write
from fit_crossfit_experts import NAMES,OUT as EXPERTS
from fit_horizon_state import save_receipt
from fit_initial_seed import prediction,restore as load_seed,train as train_seed
from fit_joint_modalities import numeric,select_with_fields
import fit_operator
from fit_signed_state import schedule
from initial_inputs import KEYS
from initial_seed import features as first_features
from local_context_operator import CUTS,SCALE,pool,query_features
from probe_repeatability import PANEL_NAMES
from regime_data import HISTORY
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"native_numeric_seed"
SEED=42
ARM="seed_signed"


def align_clock(rows):
    r=rows.copy().reset_index(drop=True)
    nominal=r.rate.astype(float)*.02
    if "dt" in r:
        assert np.allclose(r.dt,nominal)
    r["dt"]=nominal
    return r


def bind(x,h,b,point,y,rows,past):
    rows=align_clock(rows)
    rate=torch.as_tensor(rows.rate.to_numpy(),device=x.device)
    q,d=query_features(x,point,h,b,rate)
    motion=pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in CUTS],dim=2))/SCALE
    source_norm=past[1].square().mean(dim=2,keepdim=True).sqrt()
    rms=motion.square().mean(dim=2,keepdim=True).sqrt()
    motion=motion*source_norm/rms.clamp_min(1e-8)
    return dict(c=point,refs={HISTORY:h,"native":b},x=x,y=y,rows=rows,
                features=(*past,q,d),motion=motion)


def source_view(table,fold):
    frame=pd.DataFrame(fold["sources"])
    n,(x,h,b)=select_with_fields(table,frame)
    return n,(x,h,b),frame


def inner_issued(group,f,table,receipt):
    points=[]
    for name in NAMES:
        key=f"inner/{f}/{group}/{name}"
        folder=EXPERTS/"42"/key
        assert sha_file(folder/"receipt.json")==receipt["inner_models"][key]
        net=fit_operator.restore(folder,960)
        points.append(fit_operator.predict(net,table,list(range(len(table["rows"]))),"solve_aligned"))
    return torch.stack(points,dim=1)


def issue():
    panels,encoded,source,settled,data=numeric()
    OUT.mkdir(exist_ok=True)
    definition=OUT/"definition.json"
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TRANSFER_PROTOCOL.md"),data=data,
                  expert=sha_file(EXPERTS/"42"/"receipt.json"),target_values_in_cache=False,
                  seed=SEED,initial_model="SeedReadout",updates_per_fit=480)
    if not definition.exists():
        write(definition,identity)
    assert read_json(definition)==identity
    digest=sha_file(definition)
    cache=CACHE/f"dipred-numeric-initial-state-{digest[:20]}.pt"
    if (OUT/"receipt.json").exists():
        assert read_json(OUT/"receipt.json")["cache_sha256"]==sha_file(cache)
        return
    models=read_json(EXPERTS/"42"/"receipt.json")
    collections,stages,fits=[],[],{}
    for f,held in enumerate(FOLDS):
        frozen=settled[f]
        part,(x,h,b),frame=source_view(source,frozen)
        direct=frozen["train_points"].mean(dim=1)
        actual=part["y"]
        assigned=np.asarray(frozen["inner"])
        assert len(frame)==len(direct)==len(assigned)
        z=torch.empty_like(direct[:,:,0])
        for inner in (0,1,2):
            keep=np.flatnonzero(assigned!=inner).tolist()
            test=np.flatnonzero(assigned==inner).tolist()
            assert set(frame.iloc[keep].group).isdisjoint(frame.iloc[test].group)
            known=inner_issued(inner,f,part,models).mean(dim=1)
            gap=(known[test]-direct[test]).square().mean((1,2,3,4)).sqrt().max().item()
            assert gap<2e-4,(f,inner,gap)
            legal=bind(x,h,b,known.cuda(),actual,frame,part["features"][:2])
            inputs=first_features(legal,x,known.cuda(),35400+f)
            plan=schedule(legal,keep,SEED+f)
            assert set(test).isdisjoint(j for row in plan for j in row)
            out=OUT/f"{f}/inner{inner}"
            train_seed(out,inputs,known[:,:,0].cuda(),actual[:,:,0],plan,ARM,SEED,digest)
            fits[f"{f}/inner{inner}"]=sha_file(out/"receipt.json")
            z[test]=prediction(load_seed(out,480),tuple(t[test] for t in inputs),ARM)
            stages.append(dict(fold=f,inner=inner,source_windows=len(keep),issued_windows=len(test),direct_parity_rms=gap))
            print(f,inner,"numerical initial state group-held",flush=True)
        src=bind(x,h,b,direct.cuda(),actual,frame,part["features"][:2])
        training=first_features(src,x,direct.cuda(),35400+f)
        names=list(range(len(frame)))
        plan=schedule(src,names,SEED+f)
        target=OUT/f"{f}/outer"
        train_seed(target,training,direct[:,:,0].cuda(),actual[:,:,0],plan,ARM,SEED,digest)
        fits[f"{f}/outer"]=sha_file(target/"receipt.json")
        head=load_seed(target,480)
        summaries={}
        for name,origin,feature in zip(PANEL_NAMES,panels,encoded):
            _,test=fold_arrays(origin["rows"].to_dict("records"),held)
            previous=frozen["outer"][name]
            rows=origin["rows"].iloc[test].reset_index(drop=True)
            assert rows[KEYS].to_dict("records")==previous["keys"]
            point=previous["points"].mean(dim=1)
            x0=origin["x"][test]
            view=bind(x0,origin["h"][test],origin["b"][test],point.cuda(),None,rows,
                      tuple(a[test] for a in feature["features"][:2]))
            init=prediction(head,first_features(view,x0,point.cuda(),24972+f),ARM)
            summaries[name]=dict(outer_rows=rows[KEYS].to_dict("records"),direct=point,initial=init)
        assert z.isfinite().all()
        collections.append(dict(fold=f,train_rows=frame[KEYS].to_dict("records"),
                                primary_train=direct,seed_train=z,outer=summaries))
    save(dict(folds=collections,definition=digest),cache)
    pd.DataFrame(stages).to_csv(OUT/"nested_trace.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=digest,cache=cache.name,cache_sha256=sha_file(cache),fits=fits,
                 updates=len(fits)*480,future_targets_in_cache=False,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    issue()
