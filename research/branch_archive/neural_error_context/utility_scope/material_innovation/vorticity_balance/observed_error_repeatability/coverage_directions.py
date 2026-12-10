"""A matched physical assay of correction directions induced by changing training coverage."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from excitation_data import LOAD_FIELDS, catalog, indices, partition
from fit_excitation_coverage import OUT as COVERAGE, STEPS, extended, pick
from fit_fixed_coverage_state import OUT as STATE, build_cases
from fit_operator import predict, restore, train_model
from fit_orthogonal_confidence import anchors
from fit_signed_state import schedule
from probe_repeatability import PANEL_NAMES, ROOT, load_panels, select
from regime_data import CENTER, HISTORY, moments, spread
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP


ROOT_OUT = ROOT / "directions"
SECOND = ("excitation", "initialization", "history")
REPLACEMENTS = {42:7, 7:109, 109:42}


def checked_model(seed, fold, family):
    parent = COVERAGE / str(seed)
    key = f"{fold}/{family}_field_blank"
    place = parent / key
    assert sha_file(place/"receipt.json") == read_json(parent/"receipt.json")["fits"][key]
    return restore(place,STEPS[-1],False)


def crossfit(train, target, fold, model_seed, folder, identity):
    """Only fit on the complementary original Reynolds partition."""
    group = build_cases((target,))
    tr = train["rows"].group.map(group).to_numpy()
    val = target["rows"].group.map(group).to_numpy()
    assert (tr >= 0).all() and (val >= 0).all()
    prediction = torch.empty_like(target["c"])
    receipts = {}
    for part in (0,1):
        ti = np.flatnonzero(tr==part).tolist()
        vi = np.flatnonzero(val!=part).tolist()
        assert ti and vi and not set(train["rows"].iloc[ti].group)&set(target["rows"].iloc[vi].group)
        path = folder / f"inner{part}"
        order = schedule(train,ti,model_seed+fold)
        train_model(train,"solve_blank",model_seed,order,path,identity,False)
        model = restore(path,STEPS[-1],False)
        prediction[vi] = predict(model,target,vi,"solve_blank").cuda()
        receipts[str(path.relative_to(folder.parent))] = sha_file(path/"receipt.json")
    assert prediction.isfinite().all()
    return prediction,receipts


def coverage_splits(panels, encoded, groups):
    _, n, b, _ = panels
    group = partition(catalog(),groups)
    context = extended(n,b,LOAD_FIELDS,("basis","extras"))
    field = extended(encoded[1],encoded[2],("c","y"),("features",))
    parts = []
    for side in (0,1):
        ii,table = indices(context["rows"],group,side)
        parts.append((select(context,ii,table),pick(field,ii,table,("c","y"),("features",))))
    return parts


def blocks(p, a, n, r):
    """One physical direction plus three independently matched orthogonal directions."""
    v = p["c"]
    d = a-v
    energy = moments(d,d)
    directions = (a-n,r-a,p["h"]-v)
    orthogonal = [s - d*spread(moments(s,d)/energy.clamp_min(1e-12)) for s in directions]
    power = [moments(s,s) for s in orthogonal]
    active = torch.stack([energy,*power]).min(dim=0).values > 1e-10
    s = [x*spread(torch.where(active,(energy/w.clamp_min(1e-12)).sqrt(),torch.zeros_like(w)))
         for x,w in zip(orthogonal,power)]
    assert max(float(moments(d,x).abs().max()) for x in s) < 4e-7
    assert max(float((moments(x,x)-energy*active).abs().max()) for x in s) < 4e-7
    return d,dict(zip(SECOND,s)),active


def coefficient(p, residual, rates):
    out=[]
    for rate in (1,2):
        select=rates.eq(rate)
        target=(p["e"][select]*residual[select]).mean()
        power=residual[select].square().mean()
        out.append(float((target/power.clamp_min(1e-12)).clamp(-1,1)))
    return out


def rates(p):
    return torch.as_tensor(p["rows"].rate.to_numpy(),device=p["c"].device)


def scale(x, r):
    return r.new_tensor(x,dtype=torch.float32)[r-1].view(-1,1,1,1,1)


def oracle(e,d):
    return (moments(e,d)/moments(d,d).clamp_min(1e-12)).clamp(-1,1)


def physical(rows,label,p,idx,prediction,fold,step=0,seed=42):
    from fit_signed_state import inputs,readouts
    rows.extend(readouts(inputs(p,idx),prediction,label,step,seed,"numerical",fold))


def field_outputs(p,a,n,r,source_gain,second_gain):
    d,s,active = blocks(p,a,n,r)
    v = p["c"]
    e = p["y"]-v
    labels = rates(p)
    base = v+scale(source_gain,labels)*d
    optimal = v+spread(oracle(e,d))*d
    predicted = {"frozen_broad_field":a,"frozen_narrow_field":n,"seed_broad_field":r,"source_base":base}
    limits = {"truth_base":optimal}
    terms = []
    for name in SECOND:
        direction = s[name]
        gain = scale(second_gain[name],labels)
        predicted[f"source_{name}"] = base + gain*direction
        amplitude = oracle(e,direction)
        limits[f"truth_{name}"] = optimal + spread(amplitude)*direction
        positive = 2*gain*direction*e
        penalty = (gain*direction).square()
        info = p["rows"][["file","group","rate","boundary"]].reset_index(drop=True).copy()
        for key, value in (("overlap",active.float()),("energy",moments(direction,direction)),("aligned",moments(e,direction)),
                           ("predicted_gain",gain.expand_as(active)),("net",moments(positive-penalty,torch.ones_like(e))),
                           ("truth_gain",amplitude),("truth_net",moments(2*spread(amplitude)*direction*e-
                                                                      (spread(amplitude)*direction).square(),torch.ones_like(e)))):
            info[key] = value.mean((1,2,3,4)).cpu().numpy()
        terms.append(info.assign(direction=name))
    return predicted,limits,pd.concat(terms,ignore_index=True)


def run(seed):
    alternative = REPLACEMENTS[seed]
    dest = ROOT_OUT / str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    panels,encoded,identity = load_panels()
    base_fit = COVERAGE / str(seed)
    alternative_fit = COVERAGE / str(alternative)
    config = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"DIRECTIONS_PROTOCOL.md"),
                  probe_helper=sha_file(ROOT/"probe_repeatability.py"), data=identity, seed=seed, alternative=alternative,
                  coverage=sha_file(base_fit/"receipt.json"), initialization=sha_file(alternative_fit/"receipt.json"),
                  shared_crossfit=sha_file(STATE/"42"/"receipt.json") if seed==42 else None)
    lock=dest/"definition.json"
    if lock.is_file():
        assert read_json(lock)==config
    else:
        write(lock,config)
    stamp=sha_file(lock)
    rows,truth,logs,coef,roster = [],[],[],[],[]
    fits={}
    for fold,held in enumerate(FOLDS):
        (narrow,narrow_fit),(broad,broad_fit) = coverage_splits(panels,encoded,held)
        for mode, cohort in (("narrow",narrow),("broad",broad)):
            roster.append(cohort["rows"][["actual_file","group","rate","boundary"]].assign(fold=fold,pool=mode))
        fit_root=dest/str(fold)
        if seed==42:
            a,reader=anchors(broad_fit,fold,base_fit,STATE/"42",read_json(base_fit/"receipt.json"))
        else:
            a,new=crossfit(broad_fit,broad_fit,fold,seed,fit_root/"broad",stamp)
            fits.update({f"{fold}/{k}":v for k,v in new.items()})
            reader=checked_model(seed,fold,"broad")
        n,nfits = crossfit(narrow_fit,broad_fit,fold,seed,fit_root/"narrow",stamp)
        r,rfits = crossfit(broad_fit,broad_fit,fold,alternative,fit_root/"alternate",stamp)
        fits.update({f"{fold}/{k}":v for k,v in {**nfits,**rfits}.items()})
        d,s,_ = blocks(broad,a,n,r)
        source = dict(e=broad["y"]-broad["c"])
        label = rates(broad)
        base = coefficient(source,d,label)
        new = {name:coefficient(source,direction,label) for name,direction in s.items()}
        coef.extend(dict(fold=fold,rate=k+1,name=name,coefficient=x)
                    for name, coeff in (("base",base),*new.items()) for k,x in enumerate(coeff))
        nreader = checked_model(seed,fold,"narrow")
        rreader = checked_model(alternative,fold,"broad")
        for scope,p,enc in zip(PANEL_NAMES,panels,encoded):
            _,j = fold_arrays(p["rows"].to_dict("records"),held)
            test = select(p,j)
            assert not set(broad["rows"].actual_file)&set(test["rows"].file)
            a,n,r = (predict(x,enc,j,"solve_blank").cuda() for x in (reader,nreader,rreader))
            estimates,upper,trace = field_outputs(test,a,n,r,base,new)
            pred,true = [],[]
            for name,out in p["refs"].items():
                physical(pred,name,p,j,out[j],fold,seed=seed)
            for name,out in estimates.items():
                physical(pred,name,p,j,out,fold,480 if name.startswith("source") else 0,seed)
            physical(true,CENTER,p,j,test["c"],fold,seed=seed)
            for name,out in upper.items():
                physical(true,name,p,j,out,fold,480,seed)
            rows.extend(dict(z,scope=scope) for z in pred)
            truth.extend(dict(z,scope=scope) for z in true)
            logs.append(trace.assign(scope=scope,fold=fold))
        print(f"{seed} fold {fold}: source coefficients {base}, separate directions {new}",flush=True)
    for name,records in (("physical_leads.csv.gz",rows),("truth_only_leads.csv.gz",truth)):
        p = pd.DataFrame(records)
        k = ["scope","file","boundary","rate","arm","checkpoint"]
        assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
        p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
                 ).to_csv(dest/name,index=False,compression=GZIP)
    pd.concat(logs,ignore_index=True).to_csv(dest/"direction_by_window.csv",index=False)
    pd.DataFrame(coef).to_csv(dest/"source_coefficients.csv",index=False)
    pd.concat(roster,ignore_index=True).to_csv(dest/"roster.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,updates=len(fits)*STEPS[-1],fits=fits,new_native_denoises=0,
                                   new_confirmation_opened=0,products={f.name:sha_file(f) for f in dest.iterdir()
                                                                       if f.is_file() and f.name!="receipt.json"}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=sorted(REPLACEMENTS),default=42)
    run(parser.parse_args().seed)
