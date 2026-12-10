"""Score the equal-budget change with original- and Reynolds-paired uncertainty."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from fit_blend import SEEDS
from fit_split_state import BASE
from fit_mixed_piv import ARCHITECTURES, DOSES, HERE, OUT as FIT, STEPS
from kinematics_data import digest
from score_blend import KEYS, METRICS, PAIRED, file_view, read
from score_split_state import OUT as EQUAL, comparisons, book

OUT=HERE/"scores"
NATIVE_SOURCE=HERE.parent/"staged_blend_state"/"fit"/"42"
OLDER=HERE.parent/"material_innovation"/"vorticity_balance"/"measured_source_transfer"/"measured_fit"
SCOPES=("source_released","measured_original","measured_expanded","development","simulation")
PIV=("measured_original","measured_expanded")


def scope_folds(scope):
    if scope=="measured_original":
        return (0,1,2)
    if scope=="measured_expanded":
        return (3,)
    return tuple(range(4)) if scope=="source_released" else ("deployment",)


def raw_view(scope,seeds,doses,resampling=False):
    rows,history=[],{}
    allowed=(BASE,*["numeric_"+a for a in ARCHITECTURES],*[d+"_"+a for a in ARCHITECTURES for d in doses])
    for seed in seeds:
        for j in scope_folds(scope):
            p=FIT/str(seed)/str(j)/scope
            now=read(p,"physical_leads.csv.gz")
            rows.append(now[~now.arm.str.startswith(("half_","full_"))|now.arm.isin(allowed)])
            history[f"{seed}/{j}"]=digest(p/"receipt.json")
            if resampling:
                root=HERE/"resample"/str(j)/scope
                if not (root/"receipt.json").exists():
                    raise FileNotFoundError(root/"receipt.json")
                control=read(root,"physical_leads.csv.gz")
                rows.append(control[control.arm.str.startswith("resample_")])
                history[f"resample/{j}"]=digest(root/"receipt.json")
    result=pd.concat(rows,ignore_index=True)
    key=["phase","panel","role","domain","file","member","origin","rate","stratum","arm","seed","checkpoint"]
    assert result.groupby(key,dropna=False).lead.nunique().eq(20).all()
    assert not result.duplicated([*key,"lead"]).any()
    return result,history


def replay_piv(raw,scope,seeds):
    origin=["domain","file","origin","rate","lead"]
    previous=[]
    for seed in seeds:
        root=OLDER/str(seed)
        r=read(root,"physical_leads.csv.gz")
        m=r[(r.scope==scope)&(r.arm=="native")]
        native=raw[(raw.seed==seed)&(raw.arm=="native")&(raw.checkpoint==1440)]
        paired=native.merge(m[origin+["mse"]],on=origin,validate="one_to_one",suffixes=("","_old"))
        assert len(native)==len(paired)==len(m),(scope,seed,len(native),len(m))
        np.testing.assert_allclose(paired.mse,paired.mse_old,rtol=5e-6,atol=2e-8)
        fit=r[(r.scope==scope)&(r.checkpoint==480)&r.arm.isin(("expanded_signed","expanded_motion"))].copy()
        fit["arm"]="published_"+fit.arm
        for step in STEPS:
            previous.append(fit.assign(checkpoint=step,panel=scope,phase="already_opened_measured",
                                       stratum="physical_piv",member=0,role="same_facility"))
    t=pd.concat(previous,ignore_index=True)
    return file_view(t).groupby(KEYS[:-1])[METRICS].mean().reset_index()


def replay_numeric(raw,scope,physical):
    folder=EQUAL/scope
    r=read(folder,"files.csv.gz")
    r=r[(r.seed=="reference") & (r.checkpoint==480) & r.arm.isin(("native","simple","simple_refit","direct","prior_signed",
                                                                        "history_learned","empirical","fforma12"))]
    cols=["domain","panel","file","rate"]
    allow=raw[cols].drop_duplicates()
    r=r.drop(columns=["seed","checkpoint"]).merge(allow,on=cols,validate="many_to_one")
    if scope=="source_released":
        keep=("native","simple","direct")
        issued=pd.concat([read(NATIVE_SOURCE/str(j),"physical_leads.csv.gz") for j in range(4)],ignore_index=True)
        issued=issued[issued.arm.isin(keep)&issued.checkpoint.eq(480)]
        ids=physical.input_sha256.unique()
        issued=issued[issued.input_sha256.isin(ids)]
        assert len(issued)==len(ids)*len(keep)*20
        assert not issued.duplicated(["input_sha256","arm","lead"]).any()
        prior=file_view(issued).drop(columns="seed")
        assert not r.arm.isin(keep).any()
        r=pd.concat((r,prior),ignore_index=True)
    return pd.concat([r.assign(checkpoint=x) for x in STEPS],ignore_index=True)


def checks(doses,resampling=False):
    family={}
    for m in doses:
        for a in ARCHITECTURES:
            arm=m+"_"+a
            family[arm]=(BASE,"numeric_"+a,m+"_parallel_native","native","simple","simple_refit",
                         "strong_direct","direct","ordinary_ridge","empirical","measured_mean","full_ensemble",
                         "published_expanded_signed","published_expanded_motion","prior_signed","history_learned",
                         "native_free","equal_learned","fforma6","fforma12")
            if resampling:
                family[arm]+= ("resample_"+a,)
    if resampling:
        for a in ARCHITECTURES:
            family["resample_"+a]=(BASE,"numeric_"+a)
    return family


def group_intervals(result,own,old,raw):
    map_=raw[["file","group"]].drop_duplicates().set_index("file").group
    combined=pd.concat((own,old.assign(seed="reference")),ignore_index=True)
    by={k:v.set_index("file").sort_index() for k,v in combined.groupby(["seed","checkpoint","rate","arm"])}
    cache={}
    rng=np.random.default_rng(71127)
    out=[]
    for line in result.itertuples(index=False):
        key=(line.checkpoint,line.rate)
        a=by[(line.seed,*key,line.arm)][line.metric]
        ref=(line.seed,*key,line.reference)
        if ref not in by:
            ref=("reference",*key,line.reference)
        b=by[ref][line.metric]
        assert a.index.equals(b.index)
        labels=map_.loc[a.index].to_numpy()
        ids=sorted(set(labels))
        if len(ids) not in cache:
            cache[len(ids)]=rng.integers(len(ids),size=(12000,len(ids)))
        chosen=cache[len(ids)]
        values=np.array([(a[labels==g].sum(),b[labels==g].sum()) for g in ids])
        sums=values[chosen].sum(axis=1)
        t=100*(1-sums[:,0]/sums[:,1].clip(min=1e-30))
        lo,hi=np.quantile(t,[.025,.975])
        out.append([len(ids),lo,hi])
    return result.assign(reynolds_groups=[r[0] for r in out],
                         reynolds_lo=[r[1] for r in out],reynolds_hi=[r[2] for r in out])


def run(scope,seeds,doses,label):
    path=OUT/label/scope
    path.mkdir(exist_ok=True,parents=True)
    resampling=label=="resample"
    assert not resampling or seeds==(42,)
    raw,parents=raw_view(scope,seeds,doses,resampling)
    actual=book(raw,seeds)
    prior=replay_piv(raw,scope,seeds) if scope in PIV else replay_numeric(actual,scope,raw)
    checks_=checks(doses,resampling)
    paired=comparisons(actual,prior,checks=checks_)
    if scope in PIV:
        paired=group_intervals(paired,actual,prior,raw)
    combined=pd.concat((actual,prior.assign(seed="reference")),ignore_index=True)
    combined.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    combined.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"absolute.csv",index=False)
    paired.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,seeds=list(seeds),doses=list(doses),fits=parents,code=digest(Path(__file__)),
         measured_intervals_clustered_by_reynolds=scope in PIV,resampling_control=resampling,
         new_native_denoises=0,new_confirmation_opened=0)
    print(scope,flush=True)
    mask=(paired.rate=="pooled") & (paired.seed=="mean_seed") & (paired.checkpoint==1440)&(paired.metric=="mse")
    desired=(paired.reference.isin(("numeric_parallel_native","numeric_one_native","measured_mean","published_expanded_signed","frozen_split")))
    print(paired.loc[mask&desired,["domain","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=SCOPES,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=[42])
    parser.add_argument("--doses",nargs="+",choices=DOSES,default=list(DOSES))
    parser.add_argument("--label",default="pilot",choices=("pilot","repeat","resample"))
    a=parser.parse_args()
    run(a.scope,tuple(a.seeds),tuple(a.doses),a.label)
