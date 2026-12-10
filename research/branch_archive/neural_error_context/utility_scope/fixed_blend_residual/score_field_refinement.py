"""Perform original- and Reynolds-paired score comparisons of physical fields."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP,save
from score_blend import KEYS,METRICS,read
from score_mixed_piv import group_intervals,scope_folds
from score_split_state import book,comparisons

from calibration_data import SERIES
from fit_field_refinement import BASE,OUT as FIT
from refinement_net import ARMS
from stage_refinement_fields import HERE,filestamp

OUT=HERE/"scores"
REFS=(BASE,*ARMS,"motion_specialist","native_additive","native","simple_refit","ordinary_ridge","frozen_split")


def run(scope,seeds):
    stored,actions,identity=[],[],{}
    for seed in seeds:
        for fold in scope_folds(scope):
            root=FIT/str(seed)/str(fold)/scope
            stored.append(read(root,"physical_leads.csv.gz"))
            actions.append(read(root,"actions.csv.gz"))
            identity[f"{seed}/{fold}"]=filestamp(root/"receipt.json")
    current=pd.concat(stored,ignore_index=True)
    counts=current.groupby("arm").seed.nunique()
    book_=book(current[current.arm.isin(counts.index[counts.eq(len(seeds))])],seeds)
    empty=pd.DataFrame(columns=KEYS)
    pairs=comparisons(book_,empty,checks={k:REFS for k in (*ARMS,BASE)})
    pairs=group_intervals(pairs,book_,empty,current)
    label="pilot" if len(seeds)==1 else "repeat"
    path=OUT/label/scope
    path.mkdir(exist_ok=True,parents=True)
    book_.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    pairs.to_csv(path/"paired.csv",index=False)
    book_.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"absolute.csv",index=False)
    x=pd.concat(actions,ignore_index=True)
    metrics=["delta_energy","twice_alignment","dynamic_delta_energy","dynamic_twice_alignment","max_difference_inner_product"]
    k=["arm","checkpoint","file","rate","seed"]
    x=x.groupby(k)[metrics].mean().groupby(level=[0,1,2,4]).mean().groupby(level=[0,1]).mean().reset_index()
    x["net"]=x.twice_alignment-x.delta_energy
    x["dynamic_net"]=x.dynamic_twice_alignment-x.dynamic_delta_energy
    x.to_csv(path/"action_terms.csv",index=False)
    save(path,scope=scope,seeds=list(seeds),fit_receipts=identity,code=filestamp(Path(__file__)),
         new_native_denoises=0,new_confirmation_opened=0)
    q=pairs.query('rate=="pooled" and seed=="mean_seed" and metric=="mse"')
    q=q[q.reference.isin((BASE,"direct","span","unsigned_outside","motion_specialist"))]
    print(scope,flush=True)
    print(q[["arm","reference","checkpoint","effect_pct","reynolds_lo","reynolds_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seeds",type=int,nargs="+",default=[42])
    p=a.parse_args()
    for s in SERIES:
        run(s,tuple(p.seeds))
