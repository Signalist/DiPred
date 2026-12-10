"""Retrain the same direct corrector with matched explicit Native query interventions."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from coverage_directions import coverage_splits
from fit_excitation_coverage import OUT as COVERAGE, STEPS, extended, pick
from fit_operator import predict, restore, train_model
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import SCALE, pool
from native_contribution import OUT as NATIVE, positions
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"fit"
MODES=("reversed","reflected","mean")


def as_tiles(x):
    b,c,t,h,w=x.shape
    return x.reshape(b,c,t,h//2,2,w//2,2).permute(0,3,5,2,1,4,6).reshape(b,h//2,w//2,t,4*c)


def undo_tiles(u,shape):
    b,c,t,h,w=shape
    return u.reshape(b,h//2,w//2,t,c,2,2).permute(0,4,3,1,5,2,6).reshape(shape)


def separate(gap):
    return gap.mean(dim=2,keepdim=True)


def reflect(gap):
    a=as_tiles(gap.double())
    m=a.mean(dim=-2,keepdim=True)
    part=(m*a).sum(-1,keepdim=True)/m.square().sum(-1,keepdim=True).clamp_min(1e-20)
    return undo_tiles(2*m*part-a,gap.shape).to(gap)


def changed(gap,name):
    if name=="reversed":
        return gap.flip(dims=(2,))
    if name=="reflected":
        return reflect(gap)
    if name=="mean":
        return separate(gap).expand_as(gap)
    if name=="history_query":
        return torch.zeros_like(gap)
    if name=="full_direct":
        return gap
    raise ValueError(name)


def rotate_features(encoded,gap,name):
    past, error, query, direct=encoded
    update=direct.clone()
    update[:,8:10]=(changed(gap,name)/SCALE).asinh()
    assert torch.equal(update[:,:8],direct[:,:8]) and torch.equal(update[:,10:],direct[:,10:])
    return past,error,query,update


def from_panels(p,encoded,name):
    # Shift the two exact stored neural feature channels while retaining the source physical units.
    gap=pool(p["b"]-p["h"])
    assert torch.equal((gap/SCALE).asinh(),encoded["features"][-1][:,8:10])
    return dict(encoded,features=rotate_features(encoded["features"],gap,name))


def audit(p,scope):
    d=pool(p["b"]-p["h"])
    g=as_tiles(d.double())
    axes=(1,2,3,4)
    rows=[]
    for mode in MODES:
        z=changed(d,mode)
        h=as_tiles(z.double())
        energy_error=(d.square().mean(axes)-z.square().mean(axes)).abs().max().item()
        mean_error=(separate(d)-separate(z)).abs().max().item()
        gram_error=(g@ g.transpose(-1,-2)-h@h.transpose(-1,-2)).abs().max().item()
        lags=[]
        for lag in (1,4):
            lagged=lambda x: (x[:,:,lag:]-x[:,:,:-lag]).square().mean(axes)
            lags.append((lagged(d)-lagged(z)).abs().max().item())
        assert mean_error<1.5e-7
        if mode!="mean":
            assert energy_error<4e-7 and max(lags)<4e-7
        if mode=="reflected":
            assert gram_error<4e-6
        rows.append(dict(scope=scope,mode=mode,mean_max_m_s=mean_error,window_energy_max=energy_error,
                         local_temporal_gram_max=gram_error,lag1_energy_max=lags[0],lag4_energy_max=lags[1],
                         input_change_rms_m_s=(d-z).square().mean().sqrt().item()))
    return rows


def main(seed):
    panels,encoded,identity=load_panels()
    dst=OUT/str(seed)
    dst.mkdir(parents=True,exist_ok=True)
    note=dst/"definition.json"
    baseline=COVERAGE/str(seed)
    archived=NATIVE/str(seed)
    lock=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),data=identity,seed=seed,
              baseline=sha_file(baseline/"receipt.json"),archived=sha_file(archived/"receipt.json"),
              arms=list(MODES),steps=list(STEPS))
    if note.is_file():
        assert read_json(note)==lock
    else:
        write(note,lock)
    check=read_json(baseline/"receipt.json")
    views={name:tuple(from_panels(p,e,name) for p,e in zip(panels,encoded)) for name in MODES}
    raw,models,stats,roster=[],{},[],[]
    for scope,p in zip(PANEL_NAMES,panels):
        stats.extend(audit(p,scope))
    for fold,held in enumerate(FOLDS):
        _,(source,_)=coverage_splits(panels,encoded,held)
        draws=schedule(source,list(range(len(source["rows"]))),seed+fold)
        key=f"{fold}/broad_field_blank"
        previous=baseline/key
        assert sha_file(previous/"receipt.json")==check["fits"][key]
        assert read_json(previous/"order.json")==draws
        roster.append(source["rows"][["actual_file","group","rate","boundary"]].assign(fold=fold))
        tests={}
        for scope,p in zip(PANEL_NAMES,panels):
            _,held_ids=fold_arrays(p["rows"].to_dict("records"),held)
            assert not set(source["rows"].actual_file)&set(p["rows"].iloc[held_ids].file)
            tests[scope]=(inputs(p,held_ids),held_ids)
        for name,view in views.items():
            fields=extended(view[1],view[2],("c","y"),("features",))
            src=pick(fields,positions(fields,source["rows"]),source["rows"],("c","y"),("features",))
            loc=dst/str(fold)/name
            train_model(src,"solve_blank",seed,draws,loc,sha_file(note),False)
            models[f"{fold}/{name}"]=sha_file(loc/"receipt.json")
            for step in STEPS:
                net=restore(loc,step,False)
                for scope,p in zip(PANEL_NAMES,view):
                    meta,j=tests[scope]
                    out=predict(net,p,j,"solve_blank")
                    raw.extend(dict(z,scope=scope) for z in readouts(meta,out,name,step,seed,"numerical",fold))
            print(seed,fold,name,"matched physical refit complete",flush=True)
    p=pd.DataFrame(raw)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p=pd.concat((p,checked(archived,"physical_leads.csv.gz")),ignore_index=True)
    k=["scope","file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.to_csv(dst/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(dst/"query_invariants.csv",index=False)
    pd.concat(roster,ignore_index=True).to_csv(dst/"roster.csv",index=False)
    write(dst/"receipt.json",dict(definition=sha_file(note),fits=models,updates=len(models)*STEPS[-1],
                                 new_native_denoises=0,new_confirmation_opened=0,
                                 products={f.name:sha_file(f) for f in dst.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    main(parser.parse_args().seed)
