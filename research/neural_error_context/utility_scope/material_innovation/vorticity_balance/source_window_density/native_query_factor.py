"""Isolate the Native-query contribution while keeping the deployed center fixed."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import source
from fit_coordinate import STEPS, fit, issue, restore
from fit_density import OUT as FIT, ROOT, prepared, training_source
from fit_signed_state import inputs, readouts
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from train_prefix import configure


OUT = ROOT/"native_query"
ARM = "history_query"
PAIRS = (("added_fixed",ARM),(ARM,"added_zero_native"),("added_fixed","added_zero_native"),(ARM,"measured_mean"))


def main(seeds):
    configure()
    torch.set_num_threads(4)
    data, folds, provenance = source()
    train_data, issued = training_source()
    old = data["old"]
    joined, hashes = [], {}
    for seed in seeds:
        control = FIT/str(seed)
        control_stamp = control/"receipt.json"
        s = read_json(control_stamp)
        raw = control/"physical_leads.csv.gz"
        assert sha_file(raw)==s["products"][raw.name]
        joined.append(pd.read_csv(raw))
        run = OUT/str(seed)
        run.mkdir(exist_ok=True,parents=True)
        definition = run/"definition.json"
        config = dict(code=sha_file(__file__),density=sha_file(control_stamp),sources=provenance,steps=list(STEPS),
                      seed=seed,control_tag=ARM,mode="same fixed C plus strictly historical query")
        if definition.exists():
            assert read_json(definition)==config
        else:
            write(definition,config)
        tail, outputs = [], {}
        for fold,(fit_ids,held,center,_) in folds.items():
            p = control/str(fold)/"added/fixed"
            assert sha_file(p/"receipt.json")==s["fits"][f"{fold}/added/fixed"]
            assert sha_file(p/"order.json")==read_json(p/"receipt.json")["products"]["order.json"]
            order = read_json(p/"order.json")
            k = issued[str(fold)]
            bank = prepared(old,train_data,fit_ids,k["indices"],center,k["fields"].cuda(),ARM)
            target = run/str(fold)
            fit(bank,order,ARM,target,sha_file(definition),seed)
            outputs[str(fold)] = sha_file(target/"receipt.json")
            sets = [("old",old,held)]
            if fold==0:
                expanded = data["expanded"]
                sets.append(("expanded",expanded,list(range(len(expanded["x"])))))
            for step in STEPS:
                net = restore(target,step)
                for panel,value,ids in sets:
                    field,_ = issue(value,ids,net,ARM)
                    tail.extend(readouts(inputs(value,ids),field,ARM,step,seed,panel,fold))
            print(seed,fold,"matched history query",flush=True)
        rows = pd.DataFrame(tail)
        rows = rows.assign(first=rows.mse.where(rows.lead.eq(1)),early5=rows.mse.where(rows.lead.le(5)),late5=rows.mse.where(rows.lead.ge(16)))
        keys = ["panel","file","boundary","rate","arm","checkpoint"]
        assert not rows.duplicated(keys+["lead"]).any() and rows.groupby(keys).lead.nunique().eq(20).all()
        rows.to_csv(run/"physical_leads.csv.gz",index=False,compression=GZIP)
        write(run/"receipt.json",dict(definition=sha_file(definition),fits=outputs,density=sha_file(control_stamp),updates=len(folds)*STEPS[-1],
            products={"physical_leads.csv.gz":sha_file(run/"physical_leads.csv.gz")},new_native_denoises=0,new_confirmation_opened=0))
        hashes[str(seed)] = sha_file(run/"receipt.json")
        joined.append(rows)
    total = pd.concat(joined,ignore_index=True)
    table = score(total)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),seeds=hashes,updates=len(hashes)*len(folds)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,products={"paired.csv":sha_file(OUT/"paired.csv")}))
    cols = ["panel","seed_set","checkpoint","arm","reference","effect_pct","group_lo","group_hi"]
    print(table.query("rate==0 & metric=='mse'")[cols].round(6).to_string(index=False),flush=True)


def score(raw):
    rows = []
    scopes = [(str(seed),p) for seed,p in raw.groupby("seed")] + [("all",raw)]
    for setting, data in scopes:
        for step in STEPS:
            q = data[data.checkpoint.isin((0,step))]
            for tag,p in q.groupby("panel"):
                files = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],
                         as_index=False)[list(METRICS)].mean()
                for arm,ref in PAIRS:
                    for m in METRICS:
                        bound,n = grouped_bounds(files,m,arm,ref)
                        rows.extend(dict(panel=tag,seed_set=setting,checkpoint=step,arm=arm,reference=ref,metric=m,groups=n,
                                         group_lo=bound[0,v["rate"]],group_hi=bound[1,v["rate"]],**v)
                                    for v in compare(files,m,arm,ref) if v["domain"]!="macro")
    return pd.DataFrame(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7,109])
    main(p.parse_args().seeds)
