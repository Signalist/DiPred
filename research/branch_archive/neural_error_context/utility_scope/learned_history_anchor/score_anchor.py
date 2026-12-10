"""Score paired physical risks and Native direction attribution at learned history."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from fit_anchor import ARMS, BASELINES, HERE, OUT as FIT, PRIMARY, SEEDS
from fit_phase import GZIP, save, trusted
from fit_second_query import ARMS as QUERY_ARMS, OUT as QUERY_FIT
from kinematics_data import digest
from learned_reliability import OUT as RELIABILITY
from replay_sim import OUT as SIMULATION
from score_blend import KEYS, METRICS, PAIRED, file_view, read
from score_coverage import references
from score_phase import pairs
from source_references import OUT as SOURCE_REFERENCES

SCOPES=("source_balanced","source_released","development","simulation")
MECHANISMS=("observation_query","observation_only","matched_motion","native_free","scalar_mix",*QUERY_ARMS)


def get_outputs(seeds,scope,include_queries):
    result,actions,identities=[],[],{}
    for seed in seeds:
        tags=range(4) if scope.startswith("source_") else ["deployment"]
        for tag in tags:
            folder=FIT/str(seed)/str(tag)/scope
            result.append(read(folder,"physical_leads.csv.gz"))
            actions.append(read(folder,"actions.csv.gz"))
            identities[f"{seed}/{tag}"]=digest(folder/"receipt.json")
            if include_queries:
                q=QUERY_FIT/str(seed)/str(tag)/scope
                result.append(read(q,"physical_leads.csv.gz"))
                actions.append(read(q,"actions.csv.gz"))
                identities[f"query/{seed}/{tag}"]=digest(q/"receipt.json")
    raw=pd.concat(result,ignore_index=True)
    key=["domain","panel","checkpoint","arm","seed","input_sha256","lead"]
    assert not raw.duplicated(key).any()
    assert raw.groupby(key[:-1]).lead.nunique().eq(20).all()
    return raw,pd.concat(actions,ignore_index=True),identities


def approved_refs(scope,metrics):
    if scope.startswith("source_"):
        r=file_view(read(SOURCE_REFERENCES,"physical_leads.csv.gz")).drop(columns="seed")
    elif scope=="development":
        choices=["learned_constant","motion_reliability","signed_reliability"]
        q=read(RELIABILITY/"development_score","file_metrics.csv.gz")
        q=q[q.arm.isin(choices)].drop(columns="seed")
        r=pd.concat((references(),q),ignore_index=True)
    else:
        r=read(SIMULATION/"results","file_metrics.csv.gz")
        r=r[r.arm.isin(("native","direct","simple"))].groupby(KEYS[:-1])[METRICS].mean().reset_index()
    k=["domain","panel","checkpoint","rate","file"]
    allowed=metrics[k].drop_duplicates()
    q=allowed.merge(r,on=k,validate="one_to_many")
    assert not q.duplicated(KEYS[:-1]).any(),scope
    return q.assign(seed="mean_seed")


def measures(raw,scope,seeds,output):
    own=file_view(raw)
    assert own.groupby(KEYS[:-1]).seed.nunique().eq(len(seeds)).all()
    avg=own.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    q=pd.concat((own.assign(seed=lambda x:x.seed.astype(str)),avg,approved_refs(scope,avg)),ignore_index=True)
    assert not q.duplicated(KEYS).any()
    q.to_csv(output/"file_metrics.csv.gz",index=False,compression=GZIP)
    q.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(output/"absolute.csv",index=False)
    return q


def comparisons(book,output):
    rng,exact,result=np.random.default_rng(50619),{},[]
    old=("native","direct","simple","simple_refit","empirical","fforma6","fforma12","learned_constant","motion_reliability","signed_reliability")
    labels=[*KEYS[:4],"seed"]
    for stamp,p in book.groupby(labels):
        by={name:h.set_index("file").sort_index() for name,h in p.groupby("arm")}
        for arm in (*ARMS,*QUERY_ARMS):
            if arm not in by:
                continue
            checks=(*BASELINES,*MECHANISMS,*old,"equal_two_history") if arm in (PRIMARY,"native_free") else (
                "history_learned","equal_learned","source_constant","equal_two_history")
            for ref in checks:
                if ref not in by or ref==arm:
                    continue
                a,b=by[arm],by[ref]
                assert a.index.equals(b.index)
                n=len(a)
                for metric in PAIRED:
                    item=pairs(a,b,metric,rng)
                    if not item or not np.isfinite(item["effect_pct"]):
                        continue
                    if stamp[-2]=="pooled" and stamp[-1]=="mean_seed" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        item["group_lo"],item["group_hi"]=interval(a[metric].to_numpy(),b[metric].to_numpy(),*exact[n])
                    result.append(dict(zip(labels,stamp),arm=arm,reference=ref,metric=metric,**item))
    d=pd.DataFrame(result)
    d.to_csv(output/"paired.csv",index=False)
    subset=d.query('rate=="pooled" and checkpoint==480 and seed=="mean_seed" and metric=="mse"')
    print(subset.query('arm=="native_free" and reference in ["history_learned","equal_learned","source_constant","observation_only","history_pair_free","scaled_history_pair_free","native_free_motion","scalar_mix"]')[
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))
    return d


def actions(a,output):
    keys=["domain","panel","rate","file","checkpoint","arm","seed"]
    stats=["along_energy","outside_energy","along_utility","outside_utility","total_utility"]
    f=a.groupby(keys)[stats].mean().reset_index()
    f["rate"]=f.rate.astype(str)
    both=f.assign(rate="pooled").groupby(keys)[stats].mean().reset_index()
    full=pd.concat((f,both),ignore_index=True)
    assert not full.duplicated(keys).any()
    full.to_csv(output/"file_actions.csv.gz",index=False,compression=GZIP)
    result=full.groupby([x for x in keys if x not in ("file","seed")])[stats].mean().reset_index()
    np.testing.assert_allclose(result.along_utility+result.outside_utility,result.total_utility,rtol=3e-4,atol=8e-8)
    result.to_csv(output/"actions.csv",index=False)


def main(scope,seeds,include_queries):
    output=HERE/"scores"/scope
    output.mkdir(exist_ok=True,parents=True)
    r,a,identities=get_outputs(seeds,scope,include_queries)
    stats=measures(r,scope,seeds,output)
    comparisons(stats,output)
    actions(a,output)
    save(output,code=digest(Path(__file__)),scope=scope,seeds=list(seeds),fits=identities,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=SCOPES,required=True)
    p.add_argument("--seeds",choices=SEEDS,type=int,nargs="+",default=[42])
    p.add_argument("--include-queries",action="store_true")
    a=p.parse_args()
    main(a.scope,tuple(dict.fromkeys(a.seeds)),a.include_queries)
