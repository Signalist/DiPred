"""Match the additive head with unsigned and ordinary-motion observed support."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from fit_blend import draws
from fit_conditional_writes import HERE, OUT as ALIGNED, fit, predict
from fit_dynamic import setup
from fit_mixed_piv import OUT as MIXED, STEPS, base_meta, dosage, subset, union, weights
from fit_phase import GZIP, output_rows, save, trusted
from fit_split_state import BASE, prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE, OUT as BRIDGE, SPLITS, loaded_bridge
from split_state_data import assemble

OUT=HERE/"support_controls"
METHODS=("unsigned","observed_motion")
ARM,SEED="local_additive",42


def alternate(p, raw, method):
    signed, motion = (raw[k].to(p.scale.device) for k in ("signed","motion"))
    torch.testing.assert_close(signed.norm(dim=1),motion.norm(dim=1),rtol=5e-6,atol=8e-7)
    signal=(signed/p.scale).asinh().flatten(1,2)
    torch.testing.assert_close(signal,p.initial[:,40:],rtol=2e-6,atol=3e-8)
    supplied=signal.abs() if method=="unsigned" else (motion/p.scale).asinh().flatten(1,2)
    return replace(p,initial=torch.cat((p.initial[:,:40],supplied),dim=1))


def record(where,scope,p,raw,r,y):
    values=[]
    y, centre=y.cpu(),p.centre.cpu()
    for step in STEPS:
        output_rows(values,r,BASE,step,SEED,centre,y,centre)
        aligned=ALIGNED/"42"/where.name/ARM/f"step{step}.pt"
        pred,_,_=predict(p,ARM,aligned)
        output_rows(values,r,ARM,step,SEED,pred.cpu(),y,centre)
        for method in METHODS:
            match=alternate(p,raw,method)
            pred,_,_=predict(match,ARM,where/method/f"step{step}.pt")
            output_rows(values,r,method,step,SEED,pred.cpu(),y,centre)
    path=where/scope
    path.mkdir(exist_ok=True)
    a=pd.DataFrame(values)
    k=["input_sha256","arm","checkpoint"]
    assert not a.duplicated([*k,"lead"]).any() and a.groupby(k).lead.nunique().eq(20).all()
    a.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(path,scope=scope,windows=len(r),new_native_denoises=0,new_confirmation_opened=0)
    print(where.name,scope,"scored",flush=True)


def run(rows,raw,stamp,fold,types,measured_types):
    source=MIXED/"42"/str(fold)
    prior=json.loads((source/"definition.json").read_text())
    trusted(source,"substitutions.csv.gz")
    p,y,w,norms,allowed,views,identity=prepare(rows,raw,stamp,fold)
    mr,mp,my,_,bridge=loaded_bridge(fold)
    groups=SPLITS[fold]
    eligible=np.flatnonzero(mr.panel.eq("source_new")&~mr.group.isin(groups))
    initial=np.concatenate([draws(rows,allowed,s) for s in (SEED,SEED+159,SEED+160)])
    schedule,donor=dosage(rows,mr,eligible,initial,SEED)
    check=pd.read_csv(source/"substitutions.csv.gz")
    assert np.array_equal(check[["measured_i","measured_j"]].to_numpy(),donor)
    assert np.array_equal(check[["numeric_i","numeric_j"]].to_numpy(),initial[:,:2])
    weighted,risk=weights(mr,mp,my,eligible)
    assert prior["norms"]==dict(numeric=norms,measured=risk)
    path=OUT/str(fold)
    path.mkdir(exist_ok=True,parents=True)
    spec=path/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"SUPPORT_PROTOCOL.md"),source=stamp,
                    previous=digest(source/"receipt.json"),source_fit=identity,measured=bridge,
                    frozen_schedule=digest(source/"substitutions.csv.gz"),
                    aligned=digest(ALIGNED/"42"/str(fold)/ARM/"receipt.json"),theta=SEED))
    combined={k:torch.cat((types[k],measured_types[k])) for k in types}
    empty=union(p,mp)
    target,scales=torch.cat((y,my)),torch.cat((w,weighted))
    for arm in METHODS:
        f=alternate(empty,combined,arm)
        fit(f,target,scales,schedule["full"],path/arm,ARM,SEED,digest(spec))
        print(fold,arm,"trained",flush=True)
    del empty,f,target,scales
    for scope,r,x,anchors,ids,_ in views:
        if scope=="source_released":
            pack,_=assemble(r,x,anchors,ids,stamp,fold,scope)
            record(path,scope,pack,{k:x[k][ids] for k in types},r.iloc[ids],x["y"][ids])
    panel="measured_expanded" if fold==3 else "measured_original"
    chosen=np.flatnonzero(mr.panel.eq(panel)&mr.group.isin(groups))
    record(path,panel,subset(mp,chosen),{k:t[chosen] for k,t in measured_types.items()},
           base_meta(mr.iloc[chosen]),my[chosen])
    save(path,definition=digest(spec),updates=len(initial)*len(METHODS),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds",type=int,nargs="+",choices=range(4),default=list(range(4)))
    args=p.parse_args()
    setup()
    r,x,s=data("source")
    keys=("signed","motion")
    a=trusted(BRIDGE,"roster.csv.gz")
    file=CACHE/a["cache"]
    assert digest(file)==a["cache_sha256"]
    p=torch.load(file,map_location="cpu",weights_only=True)["raw"]
    for j in args.folds:
        run(r,x,s,j,{k:x[k] for k in keys},{k:p[k] for k in keys})
