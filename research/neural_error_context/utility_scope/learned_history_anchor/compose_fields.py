"""Evaluate whether independent parallel and free field readouts compose."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_exact_originals import draws, interval
from blend_state_model import projection
from fit_dynamic import setup
from fit_anchor import HERE, OUT as FIT, SEEDS, contexts_deploy, contexts_source, packet
from fit_phase import GZIP, output_rows, save
from inspect_directions import predict
from issue_anchor import data
from kinematics_data import digest
from score_anchor import KEYS, METRICS, PAIRED, file_view
from score_phase import pairs

OUT=HERE/"composition"
BLENDS=("scalar_plus_outside","equal_plus_outside","source_scaled_outside")
REFS=("scalar_mix","native_free","equal_learned","history_learned","native_state")


def evaluate(views,tag,seeds,alpha=None):
    physical,measurements,refs=[],[],{}
    for scope,r,raw,book,ids,identity in views:
        p=packet(raw,book)
        y=raw["y"][ids].cuda()
        H=p.centre[ids]
        D=p.axis[ids]
        base=.5*(H+p.native[ids])
        for seed in seeds:
            folder=FIT/str(seed)/str(tag)
            free=predict(p,"native_free",folder/"native_free",ids)
            scalar=predict(p,"scalar_mix",folder/"scalar_mix",ids)
            constrained=predict(p,"native_state",folder/"native_state",ids)
            move=free-H
            normal=move-projection(move,D)
            E=y-scalar
            reduce=(1,2,3,4)
            e=normal.square().mean(reduce)
            align=(E*normal).mean(reduce)
            loss=E.square().mean(reduce)
            totals=dict(scalar_mse=loss.cpu().numpy(),outside_norm=e.cpu().numpy(),outside_dot=align.cpu().numpy())
            meta=r.iloc[ids][["domain","panel","file","origin","rate","input_sha256"]]
            measurements.append(meta.assign(scope=scope,seed=seed,**totals))
            pair=dict(scalar_mix=scalar,native_free=free,equal_learned=base,history_learned=H,native_state=constrained,
                      scalar_plus_outside=scalar+normal,equal_plus_outside=base+normal)
            if alpha:
                pair["source_scaled_outside"]=scalar+alpha[str(seed)]*normal
            for name,v in pair.items():
                predictions=[]
                output_rows(predictions,r.iloc[ids],name,480,seed,v.cpu(),y.cpu(),H.cpu())
                physical.append(pd.DataFrame(predictions).assign(scope=scope))
            refs[f"{scope}/{tag}/{seed}"]=digest(folder/"receipt.json")
    return pd.concat(physical,ignore_index=True),pd.concat(measurements,ignore_index=True),refs


def coefficient(source):
    result={}
    for seed,t in source.groupby("seed"):
        x=t.groupby(["domain","file"])[["scalar_mse","outside_norm","outside_dot"]].mean().groupby(level=0).mean()
        z=x[["outside_norm","outside_dot"]].div(x.scalar_mse,axis=0).mean()
        result[str(seed)]=float(np.clip(z.outside_dot/max(z.outside_norm,1e-20),0.,1.))
    return result


def score(scope,raw,terms):
    output=OUT/scope
    output.mkdir(exist_ok=True)
    raw.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    terms.to_csv(output/"signed_action.csv.gz",index=False,compression=GZIP)
    f=file_view(raw)
    avg=f.groupby(KEYS[:-1])[METRICS].mean().reset_index().assign(seed="mean_seed")
    full=pd.concat((f.assign(seed=lambda v:v.seed.astype(str)),avg),ignore_index=True)
    full.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(output/"absolute.csv",index=False)
    labels=[*KEYS[:4],"seed"]
    rng,exact,stats=np.random.default_rng(41881),{},[]
    for group,p in full.groupby(labels):
        by={arm:a.set_index("file").sort_index() for arm,a in p.groupby("arm")}
        for candidate in BLENDS:
            if candidate not in by:
                continue
            for reference in REFS:
                a,b=by[candidate],by[reference]
                assert a.index.equals(b.index)
                n=len(a)
                for metric in PAIRED:
                    r=pairs(a,b,metric,rng)
                    if group[-2]=="pooled" and group[-1]=="mean_seed" and 3<=n<=10:
                        if n not in exact:
                            exact[n]=draws(n)
                        r["group_lo"],r["group_hi"]=interval(a[metric].to_numpy(),b[metric].to_numpy(),*exact[n])
                    stats.append(dict(zip(labels,group),arm=candidate,reference=reference,metric=metric,**r))
    effect=pd.DataFrame(stats)
    effect.to_csv(output/"paired.csv",index=False)
    print(scope,flush=True)
    print(effect.query('rate=="pooled" and seed=="mean_seed" and metric=="mse" and reference in ["scalar_mix","native_free"]')[
          ["domain","panel","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))
    save(output,scope=scope,new_native_denoises=0,new_confirmation_opened=0)


def main(seeds):
    OUT.mkdir(exist_ok=True)
    r,raw,stamp=data("source")
    physical,terms,refs=[],[],{}
    for fold in range(4):
        _,_,cases=contexts_source(r,raw,stamp,fold)
        p,a,i=evaluate(cases,fold,seeds)
        physical.append(p)
        terms.append(a)
        refs.update(i)
    a=pd.concat(terms,ignore_index=True)
    alpha=coefficient(a[a.scope.eq("source_released")])
    (OUT/"source_amplitude.json").write_text(json.dumps(alpha,sort_keys=True,indent=2)+"\n")
    _,_,dev=contexts_deploy(r,raw,stamp)
    v,q,z=evaluate(dev,"deployment",seeds,alpha)
    refs.update(z)
    all_points=pd.concat([*physical,v],ignore_index=True)
    all_actions=pd.concat((a,q),ignore_index=True)
    files={}
    for scope,x in all_points.groupby("scope"):
        score(scope,x,all_actions[all_actions.scope.eq(scope)])
        files[scope]=digest(OUT/scope/"receipt.json")
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"COMPOSITION_PROTOCOL.md"),seeds=list(seeds),
         issuance=refs,scopes=files,source_stamp=stamp,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=list(SEEDS))
    opt=p.parse_args()
    setup()
    main(tuple(dict.fromkeys(opt.seeds)))
