"""Run coverage and distinct-window controls with the same source draw slots."""

from coverage_design import HERE, OUT as REG

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import load_groups
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, training, trusted
from fit_regime_coverage import (STATE_ARMS, STAGES, activity_draws, coarse_blend,
                                 load_source_model, measured_slots, moments, predict_blend)
from kinematics_data import digest
from phase_corrector import predict
from strict_motion import motion_only


def planned(src,seed):
    trusted(REG,"within_file_activity.csv")
    table = pd.read_csv(REG/"within_file_activity.csv")
    high,low = activity_draws(table,measured_slots(src,STAGES[-1],seed),seed)
    rng = np.random.default_rng(seed+49501)
    files = rng.permutation(sorted(table.file.unique()))
    starts = rng.permutation(sorted(table.origin.unique()))
    flag = table.file.isin(files[:5]).eq(table.origin.isin(starts[:2]))
    assert table[flag].groupby("file").size().eq(2).all() and table[flag].groupby("origin").size().eq(5).all()
    g = dict(zip(table.case_a.to_numpy(),flag.to_numpy()))
    selected = np.vectorize(g.__getitem__)(high[:,4:])
    types = {"mixed_a":np.where(selected,high[:,4:],low[:,4:]),
             "mixed_b":np.where(~selected,high[:,4:],low[:,4:])}
    counts = {}
    alternate = np.zeros_like(high[:,4:])
    for i,r in enumerate(high[:,4:]):
        for j,k in enumerate(r):
            n = counts.get(k,0)
            alternate[i,j] = r[j] if (n%2==0)==g[k] else low[i,j+4]
            counts[k] = n+1
    rows = {key:np.c_[high[:,:4],item] for key,item in {**types,"mixed_80":alternate}.items()}
    prior = src.loc[high[:,4:].ravel()]
    for key,val in rows.items():
        got = src.loc[val[:,4:].ravel()]
        assert np.array_equal(prior.file.to_numpy(),got.file.to_numpy())
        assert np.array_equal(prior.origin.to_numpy(),got.origin.to_numpy())
        unique = len(np.unique(val[:,4:]))
        assert unique==(80 if key=="mixed_80" else 40)
    return rows


def run(seed):
    (src,x),held,fixed,identity = load_groups(with_shear=True)
    out = HERE/f"mixed_activity_{seed}"
    out.mkdir(exist_ok=True)
    plans = planned(src,seed)
    names = ("step","slot","source_index")
    trace = [pd.DataFrame(a).stack().reset_index().set_axis(names,axis=1).assign(side=key) for key,a in plans.items()]
    pd.concat(trace,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    present = fixed["anchor"]
    p = motion_only(x,src,present)
    y = x["y"].cuda()
    scale = y.new_tensor([fixed["fixed_risk"][d] for d in src.domain])
    gram,dot = moments(x,present,scale)
    spec = out/"definition.json"
    write(spec,dict(data=identity,seed=seed,anchor=present,
        protocol=digest(HERE/"ACTIVITY_MIX.md"),code=digest(HERE/"fit_activity_mix.py"),
        source_registration=digest(REG/"receipt.json"),source_draws=digest(out/"draws.csv.gz"),
        shape=dict(mixed_a=40,mixed_b=40,mixed_80=80)))
    ref = HERE/f"fits_{seed}"
    trusted(ref,"references.csv.gz")
    (out/"references.csv.gz").write_bytes((ref/"references.csv.gz").read_bytes())
    ready = [(r,v,motion_only(v,r,present)) for r,v in held]
    scores,trained = [],{}
    for side,batch in plans.items():
        folder = out/side
        folder.mkdir(exist_ok=True)
        for arm in STATE_ARMS:
            sub = folder/arm
            training(sub,p,y,scale,batch,arm,seed,digest(spec),STAGES)
            trained[f"{side}/{arm}"] = digest(sub/"receipt.json")
            for ck in STAGES:
                m = load_source_model(sub,p.shared.shape[1],ck)
                for row,v,pack in ready:
                    value = predict(m,pack,arm).cpu()
                    meta = row.assign(experiment="activity_mix",side=side)
                    output_rows(scores,meta,arm,ck,seed,value,v["y"],v[present])
            print(f"activity mix, seed {seed}, {side}/{arm}: {len(batch)} updates",flush=True)
        for ck in STAGES:
            coef = coarse_blend(gram,dot,batch,ck)
            for row,v,pack in ready:
                value = predict_blend(v,present,coef)
                meta = row.assign(experiment="activity_mix",side=side)
                output_rows(scores,meta,"batch_blend",ck,seed,value,v["y"],v[present])
    pd.DataFrame(scores).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=trained,updates=6*STAGES[-1],
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = p.parse_args()
    setup()
    run(args.seed)
