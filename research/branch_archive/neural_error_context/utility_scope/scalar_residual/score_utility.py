"""Fit and evaluate an original-separated risk diagnostic on issued endpoints."""

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from issue_utility import FIELDS, HERE, OUT as ISSUED
from kinematics_data import digest

OUT = HERE/"utility_scores"
BASE = ("rate","persistence","activity","temporal_curvature","rel_activity","issue_disagreement",
        "point_disagreement","scalar_motion")
FORMS = {
    "persistence_ridge": BASE,
    "unsigned_ridge": (*BASE,"past_signed_size","sign_temporal_concentration","motion_persistence","motion_norm_concentration"),
    "signed_ridge": (*BASE,"past_signed_size","sign_temporal_concentration","sign_to_motion","sign_persistence"),
}
REFS = ("scalar_only","spatial_only","equal","fitted_constant","persistence_ridge","unsigned_ridge")


def load(path):
    trusted(path,"windows.csv.gz")
    return pd.read_csv(path/"windows.csv.gz")


def pair(j,k):
    return ISSUED/("pair_%d_%d"%tuple(sorted((j,k))))


def benchmark(train, test, predictors):
    count = train.groupby(["domain","file"]).file.transform("size").to_numpy()
    n = train.groupby("domain").file.transform("nunique").to_numpy()
    original = 1/(count*n)
    base = train.assign(w=original)
    scale = base.groupby(["domain","file"]).mse_c.mean().groupby(level=0).mean()
    weight = original/train.domain.map(scale).to_numpy().clip(1e-12,None)
    alpha = lambda x: np.clip(x,0.,1.)
    curv = train.mse_d.to_numpy()
    dot2 = train.mse_b.to_numpy()
    coeff = float(alpha(weight@dot2/(2*max(weight@curv,1e-30))))
    results = {"scalar_only":np.zeros(len(test)),"spatial_only":np.ones(len(test)),"equal":np.full(len(test),.5),
               "fitted_constant":np.full(len(test),coeff)}
    for name, features in predictors.items():
        a, b = (v.loc[:,features].to_numpy(dtype=float) for v in [train,test])
        mean = np.average(a,axis=0,weights=original)
        stdev = np.sqrt(np.average((a-mean)**2,axis=0,weights=original)).clip(1e-8,None)
        a = np.column_stack((np.ones(len(a)),np.clip((a-mean)/stdev,-5,5)))
        b = np.column_stack((np.ones(len(b)),np.clip((b-mean)/stdev,-5,5)))
        cov = a.T@((weight*curv)[:,None]*a)
        penalty = np.diag([0., *([.03*cov[0,0]]*len(features))])
        beta = np.linalg.solve(cov+penalty,.5*(a.T@(weight*dot2)))
        results[name] = alpha(b@beta)
    results["offline_oracle"] = alpha(test.mse_b.to_numpy()/(2*test.mse_d.to_numpy().clip(1e-30,None)))
    return results


def physical(test, predictions):
    key=["domain","panel","file","fold","rate","origin","input_sha256"]
    rows=[]
    for arm, amount in predictions.items():
        result={}
        for name in FIELDS:
            c,b,d=(test[f"{name}_{k}"].to_numpy() for k in "cbd")
            result[name]=(c-amount*b+amount**2*d).clip(0.,None)
        rows.append(test[key].assign(arm=arm,alpha=amount,**result))
    return pd.concat(rows,ignore_index=True)


def summarize(raw,folder):
    labels=["domain","panel","arm","file","rate"]
    file=raw.groupby(labels)[list(FIELDS)+["alpha"]].mean().reset_index()
    pooled=file.assign(rate="pooled").groupby(labels)[list(FIELDS)+["alpha"]].mean().reset_index()
    data=pd.concat((file,pooled),ignore_index=True).assign(rate=lambda p:p.rate.astype(str))
    data.to_csv(folder/"file_metrics.csv.gz",index=False,compression=GZIP)
    data.groupby(["domain","panel","rate","arm"])[list(FIELDS)+["alpha"]].mean().reset_index().to_csv(folder/"absolute.csv",index=False)
    rng, compared=np.random.default_rng(381677),[]
    for group,v in data.groupby(["domain","panel","rate"]):
        arm={k:a.set_index("file").sort_index() for k,a in v.groupby("arm")}
        sampled=rng.integers(0,len(arm["scalar_only"]),size=(8000,len(arm["scalar_only"])))
        for candidate in [*FORMS,"fitted_constant","offline_oracle"]:
            for ref in REFS:
                if ref==candidate:
                    continue
                a,b=arm[candidate],arm[ref]
                assert a.index.equals(b.index)
                av,bv=(x[list(FIELDS)].to_numpy() for x in [a,b])
                fit=100*(1-av.mean(axis=0)/bv.mean(axis=0))
                gains=100*(1-av[sampled].mean(axis=1)/bv[sampled].mean(axis=1))
                l,h=np.quantile(gains,[.025,.975],axis=0)
                compared.extend(dict(zip(("domain","panel","rate"),group),arm=candidate,reference=ref,metric=k,
                                     effect_pct=e,group_lo=lo,group_hi=hi,files=len(a)) for k,e,lo,hi in zip(FIELDS,fit,l,h))
    score=pd.DataFrame(compared)
    score.to_csv(folder/"paired.csv",index=False)
    print(folder.name)
    print(score.query('rate=="pooled" and metric=="mse" and reference in ["fitted_constant","unsigned_ridge","spatial_only"]')[
        ["domain","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


def run():
    OUT.mkdir(exist_ok=True)
    released=load(ISSUED/"release")
    parents={}
    for mode in ("balanced","released"):
        output=OUT/mode
        output.mkdir(exist_ok=True)
        rows=[]
        for j in range(4):
            data=[load(pair(j,k)).query("fold==@k") for k in range(4) if j!=k]
            train=pd.concat(data,ignore_index=True)
            if mode=="balanced":
                k=(j+1)%4
                test=load(pair(j,k)).query("fold==@j")
            else:
                test=released.query("fold==@j")
            key=["domain","file"]
            assert not train.duplicated("input_sha256").any() and not test.duplicated("input_sha256").any()
            assert len(train.merge(test,on=key))==0
            rows.append(physical(test,benchmark(train,test,FORMS)))
            parents[str(j)]={str(k):digest(pair(j,k)/"receipt.json") for k in range(4) if j!=k}
        raw=pd.concat(rows,ignore_index=True)
        raw.to_csv(output/"window_metrics.csv.gz",index=False,compression=GZIP)
        summarize(raw,output)
        save(output,code=digest(HERE/"score_utility.py"),protocol=digest(HERE/"UTILITY_PROTOCOL.md"),sample=mode,
             endpoint_pairs=parents,released=digest(ISSUED/"release"/"receipt.json"),
             new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
