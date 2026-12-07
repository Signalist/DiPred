"""Retrain the two matched query heads with their signed observation error values removed."""
import argparse
import inspect

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_components import ANCHOR, ROOT, STEPS, OUT as BASE, datasets, features, fields
from fit_components import mean_risk_diagnostics, prediction
from fit_coordinate import fit, restore
from fit_signed_state import inputs, readouts, schedule
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked, views
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds
from score_signed_state import exact, signed
from train_prefix import configure

OUT = ROOT/"no_support"
INITIAL_TRAINER = "8526dc3e301c1a9721e9c295c02b1cf41f548e3e3675a981507c8a7520c1d026"
QUERIES = ("history_query","native_dynamic")
CONTROL = {k:f"{k}_no_support" for k in QUERIES}
PAIRS = ((QUERIES[1],QUERIES[0]),(CONTROL[QUERIES[1]],CONTROL[QUERIES[0]]),
         *((k,CONTROL[k]) for k in QUERIES),(CONTROL[QUERIES[1]],ANCHOR),
         (CONTROL[QUERIES[1]],"full_ensemble"))


def without_support(p, arm, ids=slice(None)):
    center, (past,support,current,scale) = features(p,arm,ids)
    zero = torch.zeros_like(support)
    assert support.count_nonzero().item() > 0
    return center,(past,zero,current,scale)


def train(seed):
    configure()
    old,new,sources = datasets()
    dest = OUT/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    definition = dest/"definition.json"
    main = BASE/str(seed)
    spec = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SUPPORT_CONTROL.md"),sources=sources,
                parent=sha_file(main/"receipt.json"),component_code=sha_file(inspect.getfile(features)),
                choices=CONTROL,seed=seed)
    if definition.is_file():
        previous_definition = read_json(definition)
        if previous_definition["code"] == INITIAL_TRAINER:
            spec["code"] = INITIAL_TRAINER
        assert previous_definition==spec
    else:
        write(definition,spec)
    scores,diagnosis,models = [],[],{}
    for fold, groups in enumerate(FOLDS):
        ids,held = fold_arrays(old["rows"].to_dict("records"),groups)
        extra,_ = fold_arrays(new["rows"].to_dict("records"),groups)
        merged = fields(old,new,ids,extra)
        order = schedule(merged,list(range(len(merged["x"]))),seed+fold)
        meta = inputs(old,held)
        for arm in QUERIES:
            label = CONTROL[arm]
            path = dest/str(fold)/label
            previous = main/str(fold)/arm
            assert read_json(previous/"order.json")==order
            center,cues = without_support(merged,arm)
            fit((center,cues,merged["y"]),order,"no_support",path,sha_file(definition),seed)
            models[str(path.relative_to(dest))] = sha_file(path/"receipt.json")
            hc,hq = without_support(old,arm,held)
            for step in STEPS:
                net = restore(path,step)
                pred = prediction(net,hc,hq)
                scores.extend(readouts(meta,pred,label,step,seed,"numerical",fold))
                diagnosis.extend(mean_risk_diagnostics(meta,hc.cpu(),pred,label,step,seed,fold))
            print(seed,fold,label,"fit and evaluated",flush=True)
    frame = pd.DataFrame(scores)
    assert frame.groupby(["file","boundary","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    frame = frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                         late5=frame.mse.where(frame.lead.ge(16)))
    frame.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diagnosis).to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    write(dest/"receipt.json",dict(definition=sha_file(definition),fits=models,updates=len(models)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(dest/k) for k in
        ("physical_leads.csv.gz","signed_leads.csv.gz")}))


def bracket(raw,label):
    results, interactions = [],[]
    for view, frame, metrics in views(raw):
        for step in STEPS:
            p = frame[frame.checkpoint.isin((0,step))]
            g = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],
                                                         as_index=False)[list(metrics)].mean()
            for metric in metrics:
                for a,b in PAIRS:
                    bound,n = grouped_bounds(g,metric,a,b)
                    for row in compare(g,metric,a,b):
                        rate = row["rate"]
                        if row["domain"]!="macro":
                            results.append(dict(view=view,seed_set=label,checkpoint=step,arm=a,reference=b,metric=metric,
                                group_lo=bound[0,rate],group_hi=bound[1,rate],groups=n,**row))
                val = g.pivot(index=("group","file","clock"),columns="label",values=metric)
                dynamic_from_support = (val[QUERIES[0]]-val[QUERIES[1]]) - (val[CONTROL[QUERIES[0]]]-val[CONTROL[QUERIES[1]]])
                for rate in (0,1,2):
                    r = dynamic_from_support if rate==0 else dynamic_from_support.xs(rate,level="clock")
                    r = r.groupby(level=["group","file"]).mean()
                    rng = np.random.default_rng(72068)
                    idx = rng.integers(0,len(r),size=(10000,len(r)))
                    lo,hi = np.quantile(r.to_numpy()[idx].mean(1),[.025,.975])
                    interactions.append(dict(view=view,seed_set=label,checkpoint=step,metric=metric,rate=rate,
                        interaction_mse=r.mean(),file_lo=lo,file_hi=hi,files=len(r)))
    return results,interactions


def score(seeds):
    blocks,energy,data,interactions = [],[],[],[]
    proofs, checks = {},{}
    for seed in seeds:
        new, old = OUT/str(seed), BASE/str(seed)
        s = checked(new,"signed_leads.csv.gz")
        current = checked(new,"physical_leads.csv.gz")
        p = pd.concat((checked(old,"physical_leads.csv.gz"),current),ignore_index=True)
        a,b = bracket(p,str(seed))
        checks[str(seed)] = exact(current,s)
        proofs[str(seed)] = dict(new=sha_file(new/"receipt.json"),old=sha_file(old/"receipt.json"))
        blocks.append(p)
        energy.append(s)
        data.extend(a)
        interactions.extend(b)
    if len(seeds)>1:
        a,b = bracket(pd.concat(blocks,ignore_index=True),"all")
        data.extend(a)
        interactions.extend(b)
    dest = OUT/"score"/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(data)
    table.to_csv(dest/"paired.csv",index=False)
    pd.DataFrame(interactions).to_csv(dest/"interactions.csv",index=False)
    signed(pd.concat(energy,ignore_index=True)).to_csv(dest/"signed_summary.csv",index=False)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=proofs,decomposition=checks,new_native_denoises=0,
        new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    cols = ["seed_set","rate","arm","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(table.query("checkpoint==480 & view=='full' & rate==2 & metric in ['mse','dynamic','lag4']")[cols]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","score"))
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    opt = parser.parse_args()
    if opt.action=="fit":
        for seed in opt.seeds:
            train(seed)
    else:
        score(opt.seeds)
