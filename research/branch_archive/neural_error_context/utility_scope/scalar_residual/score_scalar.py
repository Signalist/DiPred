"""Score new fields against the fixed scalar and exact pre-existing forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from fit_phase import GZIP, save
from kinematics_data import digest
from score_blend import KEYS, METRICS, PAIRED, file_view, read
from train_scalar import ANCHOR, ARMS, FROZEN, HERE, OUT as FIT, SEEDS

OUT = HERE/"scores"
PREVIOUS = ANCHOR.parent
SCOPES = ("source_balanced","source_released","development","simulation")
COMP = ("native","simple","simple_refit","direct","empirical","fforma6","fforma12",
        "prior_signed","native_staged","history_learned","native_free","scaled_history_pair_free",
        "equal_learned","source_constant","learned_constant","motion_reliability","signed_reliability")
POST = ("observed_outside","norm_matched_observed_outside","scalar_plus_outside","source_scaled_outside")


def previous(scope, keys):
    ref = read(PREVIOUS/"scores"/scope,"file_metrics.csv.gz")
    a = ref[ref.arm.isin(COMP) & ref.seed.eq(str(FROZEN))]
    b = ref[ref.arm.isin(COMP) & ref.seed.eq("mean_seed")]
    a = a.drop(columns="seed")
    b = b.drop(columns="seed").set_index(KEYS[:-1])
    a_i = a.set_index(KEYS[:-1])
    linked = pd.concat((a_i,b.loc[~b.index.isin(a_i.index)])).reset_index()
    for base in ("composition","composition_observation"):
        path = PREVIOUS/base/scope
        if not path.exists():
            continue
        o = read(path,"physical_leads.csv.gz")
        original = file_view(o[o.arm.isin(POST) & o.seed.eq(FROZEN)]).drop(columns="seed")
        linked = pd.concat((linked,original),ignore_index=True)
    available = keys.drop_duplicates()
    return available.merge(linked,on=list(available),validate="one_to_many")


def contrasts(own, refs):
    labels = [*KEYS[:4],"seed"]
    rng, exact, results = np.random.default_rng(885792), {}, []
    by_ref = {k:q for k,q in refs.groupby(KEYS[:4])}
    for group, new in own.groupby(labels):
        frame = pd.concat((new,by_ref.get(group[:-1],pd.DataFrame())),ignore_index=True)
        arms = {a:v.set_index("file").sort_index() for a,v in frame.groupby("arm")}
        n = len(arms["frozen_scalar"])
        boot = rng.integers(0,n,size=(3000,n))
        for arm in ARMS:
            a = arms[arm]
            ax = a[PAIRED].to_numpy()
            avg = ax.mean(axis=0)
            q = ax[boot].mean(axis=1)
            for k, b in arms.items():
                if k==arm or not a.index.equals(b.index):
                    continue
                bx = b[PAIRED].to_numpy()
                bv = bx.mean(axis=0)
                draws_b = bx[boot].mean(axis=1)
                safe = np.maximum(draws_b,1e-30)
                lo, hi = np.nanpercentile(100*(1-q/safe),(2.5,97.5),axis=0)
                for i, metric in enumerate(PAIRED):
                    if not np.isfinite(bv[i]) or bv[i]<=0:
                        continue
                    lower, upper = float(lo[i]),float(hi[i])
                    if group[-2]=="pooled" and group[-1]=="mean_seed" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        lower, upper = interval(ax[:,i],bx[:,i],*exact[n])
                    results.append(dict(zip(labels,group),arm=arm,reference=k,metric=metric,files=n,
                                        candidate_mse=avg[i],reference_mse=bv[i],effect_pct=100*(1-avg[i]/bv[i]),
                                        group_lo=lower,group_hi=upper))
    return pd.DataFrame(results)


def run(scope,seeds):
    path=OUT/scope
    path.mkdir(exist_ok=True,parents=True)
    works,actions,parents=[],[],{}
    for seed in seeds:
        for fold in (range(4) if scope.startswith("source") else ("deployment",)):
            folder=FIT/str(seed)/str(fold)/scope
            works.append(read(folder,"physical_leads.csv.gz"))
            actions.append(read(folder,"actions.csv.gz"))
            parents[f"{seed}/{fold}"]=digest(folder/"receipt.json")
    raw=pd.concat(works,ignore_index=True)
    keys=["domain","panel","checkpoint","arm","seed","input_sha256"]
    count=raw.groupby(keys).lead.agg(["size","min","max"])
    assert ((count["size"]==20)&(count["min"]==1)&(count["max"]==20)).all()
    files=file_view(raw)
    assert files.groupby(KEYS[:-1]).seed.nunique().eq(len(seeds)).all()
    means=files.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    current=pd.concat((files.assign(seed=files.seed.astype(str)),means),ignore_index=True)
    active=["domain","panel","checkpoint","rate","file"]
    refs=previous(scope,current[active])
    all_current=pd.concat((current,refs.assign(seed="reference")),ignore_index=True)
    all_current.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    all_current.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"absolute.csv",index=False)
    compared=contrasts(current,refs)
    compared.to_csv(path/"paired.csv",index=False)
    measures=pd.concat(actions,ignore_index=True)
    labels=["domain","panel","rate","file","checkpoint","arm","seed"]
    terms=["along_energy","outside_energy","along_gain","outside_gain","net_gain","base_mse","mean_gain","dynamic_gain"]
    measures.groupby(labels)[terms].mean().reset_index().to_csv(path/"actions.csv",index=False)
    save(path,code=digest(Path(__file__)),scope=scope,seeds=list(seeds),fits=parents,
         references=digest(PREVIOUS/"scores"/scope/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(scope)
    print(compared.query('checkpoint==480 and rate=="pooled" and seed=="mean_seed" and metric=="mse" and reference in ["frozen_scalar","observed_signed","observed_outside","norm_matched_observed_outside"]')[
        ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scope",choices=SCOPES,required=True)
    cli.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    opts=cli.parse_args()
    run(opts.scope,tuple(dict.fromkeys(opts.seeds)))
