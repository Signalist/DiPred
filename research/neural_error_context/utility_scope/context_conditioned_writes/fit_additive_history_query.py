"""Train the additive head with the second real observed-only query direction."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_after_history import released
from audit_coverage import write
from fit_additive_support import ARM,SEED
from fit_blend import draws
from fit_conditional_writes import HERE,OUT as ALIGNED,fit,predict
from fit_dynamic import setup
from fit_history_action import OUT as HISTORY,history_batch
from fit_mixed_piv import OUT as MIXED,STEPS,base_meta,dosage,subset,union,weights
from fit_phase import GZIP,output_rows,save,trusted
from fit_split_state import BASE,prepare
from issue_anchor import data
from kinematics_data import digest
from piv_bridge import CACHE,OUT as BRIDGE,SPLITS,loaded_bridge
from split_field_net import inputs
from split_state_data import assemble

OUT=HERE/"history_query"
ALT="matched_history_query"


@torch.inference_mode()
def measured(p, archived, fold, rows):
    place=HISTORY/"7"/str(fold)
    trusted(place,"draws.csv.gz")
    scheduled=pd.read_csv(place/"draws.csv.gz").source_index.to_numpy()
    assert not rows.fold.iloc[scheduled].eq(fold).any()
    q=archived["raw"]
    names=("x","h","signed","motion","rate")
    pure=history_batch({name:q[name] for name in names})
    ids=np.arange(len(q["x"]))
    second=released(pure,place/"fit",ids)
    h=archived["views"][str(fold)]["h"]
    new=inputs(q["x"],q["signed"],q["rate"],h,q["native"],second,
               archived["views"][str(fold)]["centre"])
    torch.testing.assert_close(p.native,new.native,rtol=0,atol=0)
    assert not torch.equal(new.native,new.history)
    actual=(second-h).square().sum((1,3,4))
    assert (actual>1e-12).all()
    return new,digest(place/"fit"/"step480.pt")


def record(folder,scope,meta,p,y,j):
    out=[]
    y=y.cpu()
    for step in STEPS:
        base=p.centre.cpu()
        output_rows(out,meta,BASE,step,SEED,base,y,base)
        old=ALIGNED/"42"/str(j)/ARM/f"step{step}.pt"
        current,_,_=predict(p,ARM,old)
        output_rows(out,meta,ARM,step,SEED,current.cpu(),y,base)
        proposed,_,_=predict(replace(p,native=p.history),ARM,folder/ALT/f"step{step}.pt")
        output_rows(out,meta,ALT,step,SEED,proposed.cpu(),y,base)
    dest=folder/scope
    dest.mkdir(exist_ok=True)
    frame=pd.DataFrame(out)
    key=["input_sha256","arm","checkpoint"]
    assert frame.groupby(key).lead.nunique().eq(20).all() and not frame.duplicated([*key,"lead"]).any()
    frame.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(dest,scope=scope,windows=len(meta),new_native_denoises=0,new_confirmation_opened=0)
    print(j,scope,"scored",flush=True)


def run(rows,raw,stamp,fold,archived):
    parent=MIXED/"42"/str(fold)
    trusted(parent,"substitutions.csv.gz")
    old=json.loads((parent/"definition.json").read_text())
    p,y,w,risk,eligible,views,sources=prepare(rows,raw,stamp,fold)
    m,mp,z,_,receipt=loaded_bridge(fold)
    mp,history_weight=measured(mp,archived,fold,rows)
    admitted=np.flatnonzero(m.panel.eq("source_new")&~m.group.isin(SPLITS[fold]))
    original=np.concatenate([draws(rows,eligible,k) for k in (SEED,SEED+159,SEED+160)])
    schedule,picks=dosage(rows,m,admitted,original,SEED)
    last=pd.read_csv(parent/"substitutions.csv.gz")
    assert np.array_equal(last[["measured_i","measured_j"]].to_numpy(),picks)
    assert np.array_equal(last[["numeric_i","numeric_j"]].to_numpy(),original[:,:2])
    scale,mrisk=weights(m,mp,z,admitted)
    assert old["norms"]==dict(numeric=risk,measured=mrisk)
    path=OUT/str(fold)
    path.mkdir(exist_ok=True,parents=True)
    spec=path/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),source=stamp,features=sources,measured_bridge=receipt,
                    different_history_point=history_weight,aligned=digest(ALIGNED/"42"/str(fold)/ARM/"receipt.json"),
                    prior_mix=digest(parent/"receipt.json"),protocol=digest(HERE/"NATIVE_QUERY_PROTOCOL.md")))
    packet=union(p,mp)
    fit(replace(packet,native=packet.history),torch.cat((y,z)),torch.cat((w,scale)),schedule["full"],
        path/ALT,ARM,SEED,digest(spec))
    print(fold,"history query trained",flush=True)
    for scope,r,x,anchor,idx,_ in views:
        if scope=="source_released":
            q,_=assemble(r,x,anchor,idx,stamp,fold,scope)
            record(path,scope,r.iloc[idx],q,x["y"][idx],fold)
    panel="measured_expanded" if fold==3 else "measured_original"
    ids=np.flatnonzero(m.panel.eq(panel)&m.group.isin(SPLITS[fold]))
    record(path,panel,base_meta(m.iloc[ids]),subset(mp,ids),z[ids],fold)
    save(path,definition=digest(spec),updates=len(original),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--folds",type=int,nargs="+",choices=range(4),default=list(range(4)))
    opts=a.parse_args()
    setup()
    r,x,s=data("source")
    b=trusted(BRIDGE,"roster.csv.gz")
    path=CACHE/b["cache"]
    assert digest(path)==b["cache_sha256"]
    proof=torch.load(path,map_location="cpu",weights_only=True)
    for j in opts.folds:
        run(r,x,s,j,proof)
