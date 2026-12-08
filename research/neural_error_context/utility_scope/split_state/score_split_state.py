"""Score the complete point forecast against recurrent and fixed frozen controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from fit_phase import GZIP, save
from fit_split_state import ARMS, BASE, HERE, OUT as FIT, SEEDS
from kinematics_data import digest
from score_blend import KEYS, METRICS, PAIRED, file_view, read

OUT=HERE/"scores"
PRIOR=HERE.parent/"scalar_residual"/"scores"
SCOPES=("source_balanced","source_released","development","simulation")
REFERENCES=("native","simple","simple_refit","direct","empirical","fforma6","fforma12","prior_signed",
            "native_free","history_learned","equal_learned","native_signed","frozen_scalar","source_constant")


def rows_scope(scope,seeds):
    values,anchors=[],{}
    for seed in seeds:
        for tag in (range(4) if scope.startswith("source") else ("deployment",)):
            folder=FIT/str(seed)/str(tag)/scope
            values.append(read(folder,"physical_leads.csv.gz"))
            anchors[f"{seed}/{tag}"]=digest(folder/"receipt.json")
    f=pd.concat(values,ignore_index=True)
    ids=["domain","panel","arm","checkpoint","seed","input_sha256"]
    assert not f.duplicated([*ids,"lead"]).any()
    assert f.groupby(ids).lead.nunique().eq(20).all()
    return f,anchors


def refs(scope,matching):
    older=read(PRIOR/scope,"files.csv.gz")
    older=older[older.arm.isin(REFERENCES)]
    keys=KEYS[:-1]
    # The previously scored one seed or approved mean is sufficient for a fixed comparator.
    priority={"reference":0,"mean_seed":1}
    choose=older[older.seed.isin(priority)].assign(priority=lambda x:x.seed.map(priority))
    chosen=choose.sort_values("priority").drop_duplicates(keys).drop(columns=["seed","priority"])
    match=["domain","panel","file","rate","checkpoint"]
    return matching[match].drop_duplicates().merge(chosen,on=match,validate="one_to_many")


def comparisons(own,older,checks=None):
    cols=[*KEYS[:4],"seed"]
    current={k:y for k,y in older.groupby(KEYS[:4])}
    rng=np.random.default_rng(1252419)
    exact, results={},[]
    for key,raw in own.groupby(cols):
        a=pd.concat((raw,current.get(key[:-1],pd.DataFrame())),ignore_index=True)
        by={k:v.set_index("file").sort_index() for k,v in a.groupby("arm")}
        n=len(by[BASE])
        take=rng.integers(0,n,size=(3000,n))
        for candidate,q in by.items():
            if checks is None:
                if candidate not in ARMS:
                    continue
                targets=list(by)
            elif candidate in checks:
                targets=checks[candidate]
            else:
                continue
            x=q[PAIRED].to_numpy()
            frac=x[take].mean(axis=1)
            for label in targets:
                if label==candidate or label not in by:
                    continue
                b=by[label]
                if not b.index.equals(q.index):
                    continue
                y=b[PAIRED].to_numpy()
                boot=100*(1-frac/y[take].mean(axis=1).clip(min=1e-30))
                m1,m0=x.mean(axis=0),y.mean(axis=0)
                lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
                for i,metric in enumerate(PAIRED):
                    if not np.isfinite(m0[i]) or m0[i]<=0:
                        continue
                    low,high=lo[i],hi[i]
                    if key[-2]=="pooled" and key[-1]=="mean_seed" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        low,high=interval(x[:,i],y[:,i],*exact[n])
                    results.append(dict(zip(cols,key),arm=candidate,reference=label,metric=metric,files=n,
                                        effect_pct=100*(1-m1[i]/m0[i]),group_lo=low,group_hi=high,
                                        candidate_mse=m1[i],reference_mse=m0[i]))
    return pd.DataFrame(results)


def book(physical,seeds):
    f=file_view(physical)
    assert f.groupby(KEYS[:-1]).seed.nunique().eq(len(seeds)).all()
    avg=f.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    return pd.concat((f.assign(seed=f.seed.astype(str)),avg),ignore_index=True)


def run(scope,seeds):
    p=OUT/scope
    p.mkdir(exist_ok=True,parents=True)
    raw,provenance=rows_scope(scope,seeds)
    own=book(raw,seeds)
    past=refs(scope,own)
    result=comparisons(own,past)
    full=pd.concat((own,past.assign(seed="reference")),ignore_index=True)
    full.to_csv(p/"files.csv.gz",index=False,compression=GZIP)
    full.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(p/"absolute.csv",index=False)
    result.to_csv(p/"paired.csv",index=False)
    save(p,existing=digest(PRIOR/scope/"receipt.json"),scope=scope,source_fits=provenance,seeds=list(seeds),
         scorer=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    a=result.query('rate=="pooled" and seed=="mean_seed" and checkpoint==480 and metric=="mse" and reference in ["frozen_split","parallel_native","parallel_history"]')
    print(scope,flush=True)
    print(a[["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=SCOPES,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=[42])
    a=parser.parse_args()
    run(a.scope,tuple(dict.fromkeys(a.seeds)))
