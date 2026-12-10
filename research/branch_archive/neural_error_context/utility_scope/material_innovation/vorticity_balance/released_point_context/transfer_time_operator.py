"""Diagnose time generalization versus original-trajectory generalization with matched updates."""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from acquire_poitiers import sha_file, write
from fit_numerical import terms
from fit_operator import CENTER, DIFFERENCE, ROOT, STEPS, datasets, predict, restore, train_model
from fit_signed_state import inputs, readouts, schedule
from ridge_data import FOLDS, fold_arrays
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed
from run_innovations import read_json
from train_prefix import configure

OUT = ROOT/"time_transfer"
ARMS = ("other_originals","same_originals")


def matches(dataset, regular, held):
    row = dataset["rows"]
    cues = dataset["features"][0].abs().mean((2,3,4)).cpu().numpy()
    names = [f"feature_{j}" for j in range(cues.shape[1])]
    scale = pd.concat((row[["file"]],pd.DataFrame(cues,columns=names)),axis=1).groupby("file").mean()
    scale = (scale-scale.mean())/scale.std().clip(lower=1e-6)
    delta = scale.loc[held].to_numpy()[:,None,:]-scale.loc[regular].to_numpy()[None,:,:]
    dist = np.square(delta).mean(-1)
    new,old = linear_sum_assignment(dist)
    return {regular[j]:held[i] for i,j in zip(new,old)}


def order_and_data(new,names,replacements):
    index = new["rows"]
    groups=[]
    for slot,name in enumerate(names):
        file = replacements.get(name,name)
        group = index[index.file.eq(file)].sort_values(["boundary","rate"]).copy()
        assert tuple(group.rate)==(1,2)*4 and len(group)==8
        groups.append(group.assign(source_file=file,file=f"slot_{slot:02d}"))
    meta = pd.concat(groups)
    ids = list(meta.index)
    return dict(c=new["c"][ids],y=new["y"][ids],features=tuple(t[ids] for t in new["features"]),
                rows=meta.reset_index(drop=True))


def main(seed):
    configure()
    old,new,note = datasets()
    dest = OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    definition = dest/"definition.json"
    spec = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"TIME_TRANSFER.md"),previous=note,seed=seed,
                source_models=sha_file(DIFFERENCE/str(seed)/"receipt.json"),arms=list(ARMS),steps=list(STEPS))
    if definition.exists():
        assert read_json(definition)==spec
    else:
        write(definition,spec)
    stamp = sha_file(definition)
    physical, terms_raw, models, substitutions = [],[],{},[]
    for fold,groups in enumerate(FOLDS):
        outside,held = fold_arrays(old["rows"].to_dict("records"),groups)
        train = sorted(set(old["rows"].iloc[outside].file))
        same = sorted(set(old["rows"].iloc[held].file))
        alt = matches(new,train,same)
        assert set(alt.values())==set(same)
        for a,b in sorted(alt.items()):
            substitutions.append(dict(fold=fold,removed_file=a,added_file=b))
        meta = inputs(old,held)
        physical.extend(readouts(meta,old["c"][held],CENTER,0,seed,"numerical",fold))
        order = None
        for arm,swaps in zip(ARMS,({},alt)):
            this = order_and_data(new,train,swaps)
            again = schedule(this,list(range(len(this["rows"]))),seed+fold)
            if order is None:
                order = again
            assert order==again
            folder = dest/str(fold)/arm
            train_model(this,"solve_aligned",seed,order,folder,stamp,True)
            models[str(folder.relative_to(dest))] = sha_file(folder/"receipt.json")
            for step in STEPS:
                net = restore(folder,step,True)
                forecast = predict(net,old,held,"solve_aligned")
                physical.extend(readouts(meta,forecast,arm,step,seed,"numerical",fold))
                terms_raw.extend(terms(meta,old["c"][held].cpu(),forecast,arm,step,seed,fold))
            print(seed,fold,arm,"fitted and scored",flush=True)
    p,e = pd.DataFrame(physical),pd.DataFrame(terms_raw)
    assert p.groupby(["file","boundary","arm","rate","checkpoint"]).lead.nunique().eq(20).all()
    p = p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    e.to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(substitutions).to_csv(dest/"matched_originals.csv",index=False)
    signed(e).to_csv(dest/"signed_summary.csv",index=False)
    reports=[]
    for step in STEPS:
        q=p[p.checkpoint.isin((0,step))]
        g=q.assign(clock=q.rate,label=q.arm).groupby(["domain","group","file","clock","label"],as_index=False
                                                   )[list(METRICS)].mean()
        for a,b in ((ARMS[1],ARMS[0]),(ARMS[1],CENTER),(ARMS[0],CENTER)):
            for m in METRICS:
                intervals,count=grouped_bounds(g,m,a,b)
                for r in compare(g,m,a,b):
                    if r["domain"]!="macro":
                        k=r["rate"]
                        reports.append(dict(checkpoint=step,arm=a,reference=b,metric=m,groups=count,
                            group_lo=intervals[0,k],group_hi=intervals[1,k],**r))
    table=pd.DataFrame(reports)
    table.to_csv(dest/"paired.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,decomposition=exact(p,e),
        products={f.name:sha_file(f) for f in dest.iterdir() if f.is_file() and f.name!="receipt.json"}))
    print(table.query("metric=='mse'")[["checkpoint","rate","arm","reference","effect_pct","file_lo","file_hi"]]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    main(parser.parse_args().seed)
