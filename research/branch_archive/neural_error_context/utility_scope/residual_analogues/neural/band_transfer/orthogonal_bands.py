"""Fit the component orthogonal to the ordinary-combination direction."""

import json

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from band_basis import BANDS, bands, demean, join, tile, untile
from band_readout import BASE, coefficients, parts
from episode_data import Support
from fit_material import METRICS, REFERENCES, banks, set_device
from kinematics_data import digest
from measured_attention import ID, choose
from physical_metrics import rows
from projected_phase import short_issues
from replicate_bands import HERE, make_features, organize
from revision_data import load_roles
from revision_refs import compare_simple
from screen_bands import batches

OUT = HERE / "orthogonal"
ARMS = ("native_signed","core_direct","history_signed","mispaired_time")


def orthogonal(phi, vector, dimensions):
    v=vector.unsqueeze(-1).double()
    f=phi.double()
    strength=v.square().sum(dimensions,keepdim=True).clamp_min(1e-16)
    return (f-v*((v*f).sum(dimensions,keepdim=True)/strength)).to(phi.dtype)


def subspace(phi,reference):
    avg, var=parts(phi)
    r_mean,r_dynamic=reference.mean(1),demean(reference)
    return orthogonal(avg,r_mean,(-2,)),orthogonal(var,r_dynamic,(1,-2))


def moments(f,e):
    y_mean,y_dyn=e.mean(1),demean(e)
    out=[]
    for i,(x,y) in enumerate(zip(f,(y_mean,y_dyn))):
        phi=x.flatten(0,-2).double()
        z=y.flatten().double()
        count=e.size(1) if i==0 else 1
        out.extend(((phi.T@phi)*count,(phi.T@z)*count))
    return out


def fit(data,index):
    weights=index.file.map(index.file.value_counts()).to_numpy(dtype=np.float64)**(-.5)
    normal={(k,i):None for k in ARMS for i in range(len(BANDS))}
    for subset in batches(np.arange(len(index))):
        curr={k:v[subset] for k,v in data.items()}
        source=organize(curr)
        target=bands(curr["y"]-curr[BASE])
        span=bands(curr["ordinary_logit"]-curr[BASE])
        mass=curr[BASE].new_tensor(weights[subset])[:,None,None,None,None]
        for i,(e,r) in enumerate(zip(target,span)):
            right=tile(e)*mass
            vector=tile(r)
            for arm in ARMS:
                phi=make_features(source,i,arm)
                m,u=subspace(phi,vector)
                left=m*mass[:,0].unsqueeze(-1),u*mass.unsqueeze(-1)
                term=moments(left,right)
                q=normal[arm,i]
                normal[arm,i]=term if q is None else [a+b for a,b in zip(q,term)]
    return {a:[coefficients(normal[a,i]) for i in range(len(BANDS))] for a in ARMS}


def correction(data,weights):
    outputs={arm:[] for arm in ARMS}
    max_ratio=0.
    for ix in batches(np.arange(len(data["x"]))):
        pack={k:v[ix] for k,v in data.items() if k!="y"}
        src=organize(pack)
        span=bands(pack["ordinary_logit"]-pack[BASE])
        for arm in ARMS:
            path=[]
            for i,r in enumerate(span):
                v=tile(r)
                avg,dyn=subspace(make_features(src,i,arm),v)
                w=weights[arm][i]
                d=(avg@w[0]).unsqueeze(1)+dyn@w[1]
                data_in=d.double().flatten(1)
                a=v.double().flatten(1)
                cross=(data_in*a).sum(-1).abs()
                magnitude=(data_in.square().sum(-1)*a.square().sum(-1)).clamp_min(1e-20).sqrt()
                ratio=float((cross/magnitude).max())
                max_ratio=max(max_ratio,ratio)
                assert ratio<3e-5
                path.append(untile(d,r))
            outputs[arm].append(join(path))
    return {arm:torch.cat(v) for arm,v in outputs.items()},max_ratio


def score(data,index,weights):
    nominal,y=data[BASE],data["y"]
    ordinary=data["ordinary_logit"]
    midpoint=.5*(nominal+ordinary)
    forecast={BASE:nominal,"ordinary_logit":ordinary,"midpoint":midpoint,"native":data["native"],
              "strong_state_history":data["strong_state_history"]}
    by_center={BASE:nominal,"midpoint":midpoint,"ordinary_logit":ordinary}
    delta,orth=correction(data,weights)
    for arm,d in delta.items():
        effects=[]
        for center,p in by_center.items():
            forecast[f"{arm}_{center}"]=p+d
            effects.append((2*(y-p)*d-d.square()).flatten(1).mean(1))
        assert all(torch.allclose(v,effects[0],rtol=5e-5,atol=2e-9) for v in effects)
    meta=index[[*ID,"shift"]].to_dict("records")
    raw=[r for k,v in forecast.items() for r in rows(meta,k,v,y,nominal)]
    return pd.DataFrame(raw),orth


def report(raw):
    assert not raw.duplicated([*ID,"shift","arm","lead"]).any()
    assert raw.groupby([*ID,"shift","arm"]).lead.nunique().eq(20).all()
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False)
    a=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16)))
    keys=["panel","stratum","role","domain","file","rate","arm"]
    f=a.groupby(keys)[list(METRICS)].mean().reset_index()
    f.to_csv(OUT/"physical_files.csv",index=False)
    results=[]
    for (panel,stratum),g in f.groupby(keys[:2]):
        for center in (BASE,"midpoint","ordinary_logit"):
            name=f"native_signed_{center}"
            rivals=[center,*(f"{r}_{center}" for r in ARMS if r!="native_signed")]
            for ref in rivals:
                pair=g[g.arm.isin((name,ref))]
                for metric in METRICS[:8]:
                    outcome=paired(pair,metric,"arm",name,ref)
                    results.append(dict(panel=panel,stratum=stratum,center=center,model=name,reference=ref,metric=metric,**outcome))
    pd.DataFrame(results).to_csv(OUT/"paired.csv",index=False)


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    data,labels,registry=banks()
    train,fit_index=choose(data,labels,"fit")
    develop,valid=choose(data,labels,"development")
    other,other_index,archive=load_roles(("source_selection",),["x","y",*REFERENCES])
    compare_simple(other)
    other["support"]=short_issues(other["x"],Support())
    other_index=other_index.assign(panel="staggered",stratum="all")
    assert set(fit_index.file).isdisjoint(other_index.file) and set(valid.file)==set(other_index.file)
    weights=fit(train,fit_index)
    outputs,ratios=zip(score(develop,valid.assign(shift=-1),weights),score(other,other_index,weights))
    raw=pd.concat(outputs,ignore_index=True)
    report(raw)
    lock=dict(code=digest(HERE/"orthogonal_bands.py"),basis=digest(HERE/"band_basis.py"),
              model_source=digest(HERE/"replicate_bands.py"),registered=registry,staggered=archive,fit_files=fit_index.file.nunique(),
              fit_windows=len(fit_index),held_files=valid.file.nunique(),max_normalized_orthogonality_error=max(ratios),
              held_physical_leads=len(raw),physical_mse_gain_invariant_to_center=True,native_calls=0,independent_confirmation_opened=0,
              coefficients={k:[[a.tolist() for a in p] for p in v] for k,v in weights.items()})
    (OUT/"receipt.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("Verified projected training and",len(raw),"physical held lead errors",flush=True)


if __name__=="__main__":
    main()
