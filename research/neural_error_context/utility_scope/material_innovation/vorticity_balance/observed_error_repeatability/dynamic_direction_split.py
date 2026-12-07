"""Separate window-mean and dynamic direction capacity of a matched coverage contrast."""
import argparse

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from coverage_directions import REPLACEMENTS, ROOT_OUT, SECOND, checked_model, coverage_splits, rates, scale
from conditional_exposure import from_previous
from fit_operator import predict
from fit_signed_state import inputs, readouts
from probe_repeatability import PANEL_NAMES, ROOT, load_panels, select
from regime_data import CENTER
from ridge_data import FOLDS, fold_arrays
from score_external import GZIP


OUT = ROOT / "direction_split"
PARTS = ("mean", "dynamics")
TILE = (20,8,8)


def pooled(x):
    return F.avg_pool3d(x.mean(dim=1,keepdim=True),TILE)


def spread(x):
    return x.repeat_interleave(20,dim=2).repeat_interleave(8,dim=3).repeat_interleave(8,dim=4)


def component(x, part):
    center = x.mean(dim=2,keepdim=True)
    return center.expand_as(x) if part=="mean" else x-center


def base_and_directions(p, forecasts, part):
    a,n,r = forecasts
    v = p["c"]
    d = component(a-v,part)
    directions = [component(w,part) for w in (a-n,r-a,p["h"]-v)]
    energy = pooled(d.square())
    independent = [w - d*spread(pooled(d*w)/energy.clamp_min(1e-14)) for w in directions]
    others = [pooled(w.square()) for w in independent]
    supports = torch.stack((energy,*others)).amin(0)>1e-11
    adjusted = [w*spread(torch.where(supports,(energy/e.clamp_min(1e-14)).sqrt(),torch.zeros_like(e)))
                for w,e in zip(independent,others)]
    assert max(pooled(d*w).abs().max().item() for w in adjusted)<8e-8
    if part=="dynamics":
        assert max(x.mean(dim=2).abs().max().item() for x in (d,*adjusted))<3e-6
    return d,dict(zip(SECOND,adjusted)),supports


def get_gain(error, direction, cadence):
    fits = []
    for rate in (1,2):
        trial = cadence.eq(rate)
        a = (error[trial]*direction[trial]).mean()
        p = direction[trial].square().mean()
        fits.append(float((a/p.clamp_min(1e-12)).clamp(-1,1)))
    return fits


def true_gain(error,d):
    return spread((pooled(error*d)/pooled(d.square()).clamp_min(1e-12)).clamp(-1,1))


def fit_parts(train,forecasts):
    e = train["y"]-train["c"]
    cadence=rates(train)
    fit={}
    for part in PARTS:
        d,s,_=base_and_directions(train,forecasts,part)
        fit[part] = {k:get_gain(e,w,cadence) for k,w in {"first":d,**s}.items()}
    return fit


def calculate(p,forecasts,fit):
    e = p["y"]-p["c"]
    now = rates(p)
    path = {}
    upper = {}
    for part in PARTS:
        d,s,_ = base_and_directions(p,forecasts,part)
        primary = scale(fit[part]["first"],now)*d
        optimum = true_gain(e,d)*d
        path[f"{part}_first"] = primary
        upper[f"{part}_first"] = optimum
        for name, extra in s.items():
            path[f"{part}_{name}"] = primary+scale(fit[part][name],now)*extra
            upper[f"{part}_{name}"] = optimum+true_gain(e,extra)*extra
    path["both_first"] = path["mean_first"]+path["dynamics_first"]
    for direction in SECOND:
        path[f"both_{direction}"] = path[f"mean_{direction}"]+path[f"dynamics_{direction}"]
        upper[f"both_{direction}"] = upper[f"mean_{direction}"]+upper[f"dynamics_{direction}"]
    upper["both_first"] = upper["mean_first"]+upper["dynamics_first"]
    if "dynamics_excitation" in upper:
        assert upper["dynamics_excitation"].mean(dim=2).abs().max()<3e-6
    return path,upper


def run(seed):
    panels,encoded,identity = load_panels()
    dest=OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock=dest/"definition.json"
    definition=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMIC_PROTOCOL.md"),
                    directions=sha_file(ROOT_OUT/str(seed)/"receipt.json"),data=identity,parts=list(PARTS),tile=list(TILE))
    if lock.is_file():
        assert read_json(lock)==definition
    else:
        write(lock,definition)
    learned,truth,coefficients=[],[],[]
    for fold,held in enumerate(FOLDS):
        train,forecast=from_previous(coverage_splits(panels,encoded,held),fold,seed)
        fit=fit_parts(train,forecast)
        for part, entries in fit.items():
            for arm, values in entries.items():
                coefficients.extend(dict(fold=fold,component=part,arm=arm,rate=i+1,gain=g) for i,g in enumerate(values))
        readers=[checked_model(s,fold,p) for s,p in ((seed,"broad"),(seed,"narrow"),(REPLACEMENTS[seed],"broad"))]
        for scope,p,enc in zip(PANEL_NAMES,panels,encoded):
            _,j=fold_arrays(p["rows"].to_dict("records"),held)
            current=select(p,j)
            assert not set(train["rows"].actual_file)&set(current["rows"].file)
            prediction=tuple(predict(net,enc,j,"solve_blank").cuda() for net in readers)
            path,upper=calculate(current,prediction,fit)
            meta=inputs(p,j)
            for table, family in ((learned,path),(truth,upper)):
                table.extend(dict(z,scope=scope) for z in readouts(meta,current["c"],CENTER,0,seed,"numerical",fold))
                for arm, increment in family.items():
                    q=current["c"]+increment
                    table.extend(dict(z,scope=scope) for z in readouts(meta,q,arm,480,seed,"numerical",fold))
        print(f"{seed} fold {fold} mean and time-varying axes scored",flush=True)
    for name,rows in (("causal",learned),("truth_only",truth)):
        table=pd.DataFrame(rows)
        k=["scope","file","boundary","rate","arm"]
        assert not table.duplicated(k+["lead"]).any() and table.groupby(k).lead.nunique().eq(20).all()
        table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),late5=table.mse.where(table.lead.ge(16))
                     ).to_csv(dest/f"{name}_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coefficients).to_csv(dest/"source_gains.csv",index=False)
    write(dest/"receipt.json",dict(definition=sha_file(lock),updates=0,new_native_denoises=0,new_confirmation_opened=0,
                                   products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=sorted(REPLACEMENTS),default=42)
    run(parser.parse_args().seed)
