"""Retrain the three missing Native-versus-history corners under the expanded source schedule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from context_data import SEEDS, SIGNED
from crossed_native import fields_for
from fit_dynamic import setup
from fit_members import HERE, STAGES, source_bank
from fit_phase import GZIP, output_rows, points, save, training, trusted
from fit_regime_coverage import load_source_model
from kinematics_data import digest
from phase_corrector import predict
from score_phase import pairs

OUT = HERE/"native_cross"
CORNERS = {"ridge_history_query":("ordinary_ridge","strict_history"),
           "history_native_query":("strict_history","native"),
           "history_only":("strict_history","strict_history")}
CONTRASTS = (("ridge_native_query","ridge_history_query"),("history_native_query","history_only"),
             ("ridge_native_query","history_only"),("ridge_native_query","matched_motion"),
             ("history_only","prior_odd"),("ridge_native_query","prior_odd"))
METRICS = ("mse","mean_field","dynamic","first","early5","late5","lag1","lag4")


def fit(seed,src,fields,held,fixed,identity):
    prior = HERE/f"fits_{seed}"
    trusted(prior,"draws.csv.gz")
    earlier = pd.read_csv(prior/"draws.csv.gz").query('design=="expanded_full"')
    draw = earlier.source_index.to_numpy().reshape(STAGES[-1],8)
    assert fixed["anchor"]=="ordinary_ridge"
    root = OUT/str(seed)
    root.mkdir(exist_ok=True)
    previous = digest(prior/"receipt.json")
    spec = root/"definition.json"
    write(spec,dict(seed=seed,code=digest(Path(__file__)),protocol=digest(HERE/"CROSS_PROTOCOL.md"),
                    fit=previous,data=identity,draws=digest(prior/"draws.csv.gz"),corners=CORNERS))
    y = fields["y"].cuda()
    scale = y.new_tensor([fixed["fixed_risk"][j] for j in src.domain])
    all_rows,receipts = [],{}
    for name,(anchor,query) in CORNERS.items():
        train = fields_for(fields,src,anchor,query)
        evaluation = [(rows,book,fields_for(book,rows,anchor,query)) for rows,book in held]
        folder = root/name
        training(folder,train,y,scale,draw,SIGNED,seed,digest(spec),STAGES)
        receipts[name] = digest(folder/"receipt.json")
        for checkpoint in STAGES:
            model = load_source_model(folder,train.shared.shape[1],checkpoint)
            for rows,book,pack in evaluation:
                output_rows(all_rows,rows,name,checkpoint,seed,predict(model,pack,SIGNED).cpu(),book["y"],book[anchor])
        print(seed,name,flush=True)
    raw = pd.DataFrame(all_rows)
    raw.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    trusted(prior,"physical_leads.csv.gz")
    trusted(prior,"references.csv.gz")
    p = pd.read_csv(prior/"physical_leads.csv.gz",low_memory=False).query('side=="expanded_full" and arm in ("aligned","matched_motion")')
    p = p.assign(arm=p.arm.replace({"aligned":"ridge_native_query"}))
    ref = pd.read_csv(prior/"references.csv.gz",low_memory=False).query('arm=="prior_odd"')
    complete = pd.concat((points(raw),points(p),*(points(ref.assign(checkpoint=s)) for s in STAGES)),ignore_index=True)
    complete.to_csv(root/"windows.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),fits=receipts,previous=previous,updates=3*STAGES[-1],
         new_native_denoises=0,new_confirmation_opened=0)
    return complete


def report(table):
    names = ["domain","panel","checkpoint","seed"]
    frames = [table.assign(seed=table.seed.astype(str)),table.assign(seed="mean_seed")]
    rng = np.random.default_rng(4381)
    result = []
    for values,group in pd.concat(frames,ignore_index=True).groupby(names):
        methods = {arm:q.groupby("file")[list(METRICS)].mean() for arm,q in group.groupby("arm")}
        for a,b in CONTRASTS:
            assert methods[a].index.equals(methods[b].index)
            for metric in METRICS:
                scored = pairs(methods[a],methods[b],metric,rng)
                if scored:
                    result.append(dict(zip(names,values),arm=a,ref_arm=b,metric=metric,**scored))
    pd.DataFrame(result).to_csv(OUT/"paired.csv",index=False)


def run(seeds):
    OUT.mkdir(exist_ok=True)
    _,src,fields,held,fixed,identity = source_bank()
    report(pd.concat([fit(seed,src,fields,held,fixed,identity) for seed in seeds],ignore_index=True))
    save(OUT,fit={seed:digest(OUT/str(seed)/"receipt.json") for seed in seeds},seeds=seeds,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    setup()
    run(p.parse_args().seeds)
