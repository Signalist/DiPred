"""Build a group-cross-fitted neural anchor and match the strongest source-fit competitor."""
import argparse
import inspect

import numpy as np
import pandas as pd
import torch

from acquire import CACHE,save
from acquire_poitiers import sha_file,write
from fit_excitation_coverage import STEPS,extended
from fit_larger_sources import OUT as LARGER,older
from fit_operator import predict,restore,train_model
from fit_signed_state import inputs,readouts,schedule
from probe_repeatability import PANEL_NAMES,load_panels
from regime_data import CENTER,HISTORY,moments,spread
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_expanded_controls import ROOT,fold_bundle


OUT=ROOT/"anchor"
INNER=3
CLIP=1.
INITIAL_CODE='3319923c08951753fee734f6e191d62e4be794667a187e1ad8f96073b146469f'
CANDIDATES=("expanded_source_one","expanded_source_two")


def grouped_split(rows):
    counts=rows.groupby("group").size().to_dict()
    assign={}
    loads=[0]*INNER
    for name,k in sorted(counts.items(),key=lambda z:(-z[1],z[0])):
        group=min(range(INNER),key=lambda j:loads[j])
        assign[int(name)]=group
        loads[group]+=k
    assert min(loads)>0
    return assign


def anchor_dirs(v,a,h):
    d=a-v
    contrast=h-v
    energy=moments(d,d)
    normal=contrast-spread(moments(contrast,d)/energy.clamp_min(1e-12))*d
    power=moments(normal,normal)
    stable=(energy>1e-10)&(power>1e-10)
    rescale=torch.where(stable,(energy/power.clamp_min(1e-12)).sqrt(),torch.zeros_like(energy))
    extra=normal*spread(rescale)
    assert moments(extra,d).abs().max().item()<2e-6
    return d,extra


def by_clock(rate,x):
    return x[rate-1].view(-1,1,1,1,1)


def calibration(e,d,s,rate):
    columns=[]
    for field in (d,s):
        gain=[]
        for r in (1,2):
            j=rate.eq(r)
            fit=(e[j]*field[j]).mean()/field[j].square().mean().clamp_min(1e-12)
            gain.append(float(fit.clamp(-CLIP,CLIP)))
        columns.append(gain)
    return e.new_tensor(columns)


def crossfit(source,fold,seed,dest,stamp):
    assign=grouped_split(source["rows"])
    parts=source["rows"].group.map(assign).to_numpy()
    assert set(parts)==set(range(INNER))
    predicted=torch.empty_like(source["c"])
    notes={}
    for inner in range(INNER):
        fit=np.flatnonzero(parts!=inner).tolist()
        sample=np.flatnonzero(parts==inner).tolist()
        train_groups=set(source["rows"].iloc[fit].group)
        score_groups=set(source["rows"].iloc[sample].group)
        assert train_groups.isdisjoint(score_groups) and len(sample)>0 and len(fit)>=16
        draws=schedule(source,fit,seed+fold)
        location=dest/str(fold)/str(inner)
        train_model(source,"solve_blank",seed,draws,location,stamp,False)
        model=restore(location,480,False)
        predicted[sample]=predict(model,source,sample,"solve_blank").cuda()
        notes[f"{fold}/{inner}"]=sha_file(location/"receipt.json")
    return predicted,assign,notes


def fit_reader(earlier,fold):
    k=f"{fold}/expanded_blank"
    p=earlier/k
    assert sha_file(p/"receipt.json")==read_json(earlier/"receipt.json")["fits"][k]
    return restore(p,480,False)


def wrapper_history(p,additional,source):
    history={str(r.file):None for r in source["rows"].itertuples()}
    fields={}
    for panel in (p[0],p[3],additional):
        for i,r in enumerate(panel["rows"].itertuples(index=False)):
            if r.file in history:
                k=(r.file,int(r.boundary),int(r.rate))
                assert k not in fields
                fields[k]=panel["refs"][HISTORY][i].cuda()
    return torch.stack([fields[(r.file,int(r.boundary),int(r.rate))] for r in source["rows"].itertuples()]).cuda()


def run(seed):
    panels,encoded,identity=load_panels()
    additional,extra=older()
    earlier=LARGER/str(seed)
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"ANCHOR_PROTOCOL.md"),data=identity,
              larger=sha_file(earlier/"receipt.json"),extra=extra,seed=seed,model=sha_file(inspect.getfile(train_model)),
              groups=INNER,clip=CLIP)
    if lock.is_file():
        before=read_json(lock)
        if before["code"]==INITIAL_CODE:
            spec["code"]=INITIAL_CODE
        assert before==spec
    else:
        write(lock,spec)
    ancestry={}
    raw,cal,split,risks=[],[],[],[]
    oof=[]
    for fold,held in enumerate(FOLDS):
        source=fold_bundle(panels,encoded,additional,held)
        assert not set(source["rows"].group)&set(held)
        guessed,assign,notes=crossfit(source,fold,seed,dest,sha_file(lock))
        ancestry.update(notes)
        h=wrapper_history(panels,additional,source)
        v=source["c"]
        rate=torch.as_tensor(source["rows"].rate.to_numpy(),device=v.device)
        d,s=anchor_dirs(v,guessed,h)
        coeff=calibration(source["y"]-v,d,s,rate)
        roster=source["rows"][["file","group","boundary","rate"]].copy()
        roster["inner_group"]=roster.group.map(assign)
        split.append(roster.assign(fold=fold))
        for j in range(2):
            cal.append(dict(fold=fold,rate=j+1,alpha=float(coeff[0,j]),beta=float(coeff[1,j])))
        for label,estimate in (("V",v),("crossfit",guessed),("two",v+by_clock(rate,coeff[0])*d+by_clock(rate,coeff[1])*s)):
            score=(estimate-source["y"]).square().mean((1,2,3,4)).cpu().numpy()
            risks.append(roster.assign(fold=fold,arm=label,mse=score))
        oof.append(dict(anchor=guessed.cpu(),index=roster.to_dict("records"),alpha_beta=coeff.cpu()))
        model=fit_reader(earlier,fold)
        for scope,p,q in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(source["rows"].file)&set(p["rows"].iloc[j].file)
            a=predict(model,q,j,"solve_blank").cuda()
            c=p["c"][j]
            rh=p["h"][j]
            ds,ss=anchor_dirs(c,a,rh)
            rr=torch.as_tensor(p["rows"].iloc[j].rate.to_numpy(),device=c.device)
            one=c+by_clock(rr,coeff[0])*ds
            both=one+by_clock(rr,coeff[1])*ss
            meta=inputs(p,j)
            for label,output in zip(CANDIDATES,(one,both)):
                raw.extend(dict(row,scope=scope) for row in readouts(meta,output,label,0,seed,"numerical",fold))
        print(seed,fold,"matched source-fit controls",flush=True)
    p=pd.DataFrame(raw)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(earlier,"physical_leads.csv.gz")),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(split,ignore_index=True).to_csv(dest/"split.csv",index=False)
    pd.concat(risks,ignore_index=True).to_csv(dest/"oof_physical_risk.csv",index=False)
    pd.DataFrame(cal).to_csv(dest/"coefficients.csv",index=False)
    cache=CACHE/f"dipred-expanded-anchor-{sha_file(lock)[:18]}.pt"
    save({"folds":oof},cache)
    write(dest/"receipt.json",dict(definition=sha_file(lock),reader_code=sha_file(__file__),fits=ancestry,updates=len(ancestry)*STEPS[-1],
                                   oof_cache=cache.name,oof_sha256=sha_file(cache),new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    run(cli.parse_args().seed)
