"""Fit a simple source-only persistence competitor for the learned initial correction."""

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_measured_scope import with_columns
from fit_signed_state import inputs,readouts
from initial_inputs import ROOT,KEYS,SEED,fields,fold,observed,sources
from issue_nested_seed import OUT as NESTED
from physical_scores import fit_scores
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"persistence"
MODES=("fitted_seed_persistence","fitted_motion_persistence")


def motion(x,source):
    d=x[:,:,-1]-x[:,:,-2]
    scale=source.square().mean((1,2,3),keepdim=True).sqrt()
    return d*(scale/d.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1e-8))


def solve(states,truth,rate):
    values=[]
    for clock in (1,2):
        selected=rate.eq(clock)
        direction=states[selected].unsqueeze(2).double()
        actual=truth[selected].double()
        a=(direction*actual).sum(dim=(0,1,3,4))
        b=direction.square().sum()
        values.append((a/b.clamp_min(1e-12)).clamp(0,3).float())
    return torch.stack(values)


def run():
    p,groups,middle,data=sources()
    bank=fields((*p.values(),middle))
    n=read_json(NESTED/"receipt.json")
    path=CACHE/n["cache"]
    assert sha_file(path)==n["cache_sha256"] and not n["future_targets_in_cache"]
    seed=torch.load(path,map_location="cpu",weights_only=True)
    rows,weights=[],[]
    for f,h in enumerate(groups):
        _,_,source,labels,legal,ids,scope=fold(p,h,middle,f)
        release=seed["folds"][f]
        assert release["train_rows"]==source["rows"][KEYS].to_dict("records")
        assert release["outer_rows"]==legal["rows"][KEYS].to_dict("records")
        d,v,z,u=(release[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        r,s=(torch.as_tensor(x["rows"].rate.to_numpy(),device=v.device) for x in (source,legal))
        y=inputs(labels,ids)
        fixed=v.clone()
        fixed[:,:,0]+=u
        rows.extend(dict(a,scope=scope) for a in readouts(y,fixed,"seed_only",0,SEED,"measured",f))
        input_states=(z,motion(observed(source,bank),z))
        future_states=(u,motion(observed(legal,bank),u))
        for arm,train,test in zip(MODES,input_states,future_states):
            w=solve(train,source["y"]-d,r)
            values=v+test.unsqueeze(2)*w[s-1][:,None,:,None,None]
            values[:,:,0]=fixed[:,:,0]
            rows.extend(dict(a,scope=scope) for a in readouts(y,values,arm,480,SEED,"measured",f))
            weights.extend(dict(arm=arm,fold=f,scope=scope,rate=rank,lead=j,weight=weight)
                           for rank,loc in enumerate(w.tolist(),1) for j,weight in enumerate(loc,1))
    q=with_columns(pd.DataFrame(rows))
    references=[(a,"seed_only") for a in MODES]+[(MODES[0],MODES[1])]
    score=fit_scores(q,references,(480,))
    OUT.mkdir(exist_ok=True)
    products={"physical_leads.csv.gz":q,"paired.csv":score,"lead_coefficients.csv":pd.DataFrame(weights)}
    for name,table in products.items():
        table.to_csv(OUT/name,index=False,compression="gzip" if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PERSISTENCE_PROTOCOL.md"),
          nested=sha_file(NESTED/"receipt.json"),data=data,new_native_denoises=0,new_confirmation_opened=0,
          products={name:sha_file(OUT/name) for name in products}))
    print(score.query("rate==0&view=='full'&metric in ['mse','dynamic','lag1','lag4','first','early5','late5']")[
          ["scope","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    run()
