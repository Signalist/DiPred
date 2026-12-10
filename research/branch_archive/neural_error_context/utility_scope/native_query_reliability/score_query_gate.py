"""Score routed residuals against actual fixed forecasts on matched original files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit_additive_history_query import ALT,OUT as HISTORY
from fit_phase import GZIP,save
from fit_query_gate import HERE,OUT as FIT
from fit_split_state import BASE
from kinematics_data import digest
from query_gate import ARMS
from score_blend import KEYS,METRICS,file_view,read
from score_conditional_writes import conditional
from score_mixed_piv import PIV,SCOPES,group_intervals,replay_numeric,replay_piv,scope_folds
from score_split_state import book,comparisons

OUT=HERE/"scores"
REFS=(BASE,"local_additive",ALT,"full_one_native","numeric_one_native","full_parallel_native","native",
      "simple","simple_refit","direct","strong_direct","ordinary_ridge","measured_mean","full_ensemble",
      "history_learned","native_free","prior_signed","empirical","fforma6","fforma12","published_expanded_signed",
      "published_expanded_motion",*ARMS)


def cohort(scope,seeds):
    fixed,cond,ref=conditional(scope,seeds)
    seen,extra,routes,stamps=[],[],[],{}
    ids=["input_sha256","seed","checkpoint","lead"]
    for seed in seeds:
        for fold in scope_folds(scope):
            path=FIT/str(seed)/str(fold)/scope
            raw=read(path,"physical_leads.csv.gz")
            base=raw[raw.arm.eq(BASE)][[*ids,"mse"]]
            prior=fixed[fixed.arm.eq(BASE)&fixed.seed.eq(seed)][[*ids,"mse"]]
            proof=base.merge(prior,on=ids,validate="one_to_one",suffixes=("","_old"))
            assert len(proof)==len(base)
            np.testing.assert_allclose(proof.mse,proof.mse_old,rtol=2e-6,atol=2e-9)
            seen.append(raw[~raw.arm.eq(BASE)])
            routes.append(read(path,"routes.csv.gz"))
            stamps[f"{seed}/{fold}"]=digest(path/"receipt.json")
            if seed==42 and fold!="deployment":
                comp=read(HISTORY/str(fold)/scope,"physical_leads.csv.gz")
                c=comp[comp.arm.eq(ALT)]
                assert set(c.input_sha256)==set(base.input_sha256)
                extra.append(c)
    contrast=pd.concat(seen,ignore_index=True)
    present=contrast.groupby("arm").seed.nunique().loc[lambda q:q.eq(len(seeds))].index
    contrast=contrast[contrast.arm.isin(present)]
    fixed=fixed[fixed.arm.isin(REFS)]
    raw=pd.concat((fixed,contrast),ignore_index=True)
    assert not raw.duplicated([*ids,"arm"]).any()
    h=pd.concat(extra,ignore_index=True) if extra else None
    if len(seeds)==1 and h is not None:
        raw=pd.concat((raw,h),ignore_index=True)
        h=None
    return raw,h,pd.concat(routes,ignore_index=True),dict(fits=stamps,conditional=cond,mixed_models=ref)


def score(scope,seeds,label):
    raw,history,gates,proof=cohort(scope,seeds)
    current=book(raw,seeds)
    archive=replay_piv(raw,scope,seeds) if scope in PIV else replay_numeric(current,scope,raw)
    if history is not None:
        h=file_view(history).drop(columns="seed")
        archive=pd.concat((archive,h),ignore_index=True)
    table=comparisons(current,archive,checks={a:REFS for a in ARMS})
    if scope in PIV:
        table=group_intervals(table,current,archive,raw)
    path=OUT/label/scope
    path.mkdir(exist_ok=True,parents=True)
    reference=pd.concat((current,archive.assign(seed="reference")),ignore_index=True)
    reference.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    reference.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"physical_mean.csv",index=False)
    table.to_csv(path/"paired.csv",index=False)
    values=["native_query_weight","native_query_spatial_std"]
    assert gates[values].min().min()>=0 and gates[values].max().max()<=1
    k=["seed","arm","domain","panel","rate","step","file","lead"]
    by=gates.groupby(k)[values].mean().reset_index()
    by.to_csv(path/"routes_by_original.csv.gz",index=False,compression=GZIP)
    by.groupby(k[:-2])[values].mean().reset_index().to_csv(path/"mean_route.csv",index=False)
    save(path,scope=scope,seeds=list(seeds),matched_releases=proof,code=digest(Path(__file__)),
         new_native_denoises=0,new_confirmation_opened=0)
    focus=table.query('checkpoint==1440 and rate=="pooled" and seed=="mean_seed" and metric=="mse"')
    wanted=focus.reference.isin(("local_additive",ALT,"numeric_one_native","scalar_query","global_signed_query","local_unsigned_query"))
    print(scope,flush=True)
    print(focus.loc[wanted,["domain","arm","reference","effect_pct","group_lo","group_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--scope",choices=SCOPES,required=True)
    a.add_argument("--seeds",type=int,nargs="+",default=[42])
    a.add_argument("--label",choices=("pilot","repeat"),default="pilot")
    x=a.parse_args()
    score(x.scope,tuple(x.seeds),x.label)
