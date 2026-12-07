"""Calibrate the deployed narrow head on permitted labels from disjoint training times."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from calibrate import coefficients, estimate_terms, evaluate, score
from canonical_fields import source
from fit_coordinate import STEPS, restore
from fit_density import prepared, training_source
from run_innovations import read_json
from run_window_factor import FIT, HEAD, ROOT
from score_external import GZIP
from train_prefix import configure


OUT = ROOT/"held_times"
FIELDS = ("dot","energy","window_mean_dot","window_mean_energy","dynamic_dot","dynamic_energy")


def calibrate(seed, old, folds, more, issued):
    source_model = FIT/str(seed)
    profile = []
    for fold,(previous,held,center,_) in folds.items():
        q = issued[str(fold)]
        new = q["indices"]
        bank = prepared(old,more,previous,new,center,q["fields"].cuda(),HEAD)
        rows = pd.concat((old["rows"].iloc[previous],more["rows"].iloc[new]),ignore_index=True)
        path = source_model/str(fold)/"mixed"
        r = read_json(source_model/"receipt.json")
        stamp = path/"receipt.json"
        assert sha_file(stamp)==r["fits"][f"{fold}/mixed"]
        assert sha_file(path/"order.json")==read_json(stamp)["products"]["order.json"]
        visited = {i for batch in read_json(path/"order.json") for i in batch}
        picks = [i for i in rows.index if i not in visited]
        unseen = rows.loc[picks,["file","group","boundary","rate"]].reset_index(drop=True)
        unseen["source"] = ["edge" if i<len(previous) else "interior" for i in picks]
        assert set(unseen.file).isdisjoint(old["rows"].iloc[held].file)
        counts = unseen.groupby(["file","source","rate"]).size().unstack("source")
        assert counts.edge.eq(1).all() and counts.interior.eq(3).all()
        c,features,y = bank
        moments = estimate_terms(restore(path,STEPS[-1]),c,features,y,picks)
        profile.append(pd.concat((unseen,pd.DataFrame(moments,columns=FIELDS)),axis=1).assign(fold=fold))
    data = pd.concat(profile,ignore_index=True)
    grouped = data.groupby(["fold","file","rate","source"],as_index=False)[list(FIELDS)].mean()
    return data,coefficients(grouped)


def main():
    configure()
    torch.set_num_threads(4)
    data,folds,trace = source()
    more,issued = training_source()
    results, rows, manifests = [],[],{}
    for seed in (42,7,109):
        profile,coef = calibrate(seed,data["old"],folds,more,issued)
        forecasts,oracle = evaluate(data,folds,seed,coef)
        results.append(forecasts)
        rows.extend(score(forecasts,str(seed)))
        out = OUT/str(seed)
        out.mkdir(exist_ok=True,parents=True)
        profile.to_csv(out/"unused_time_windows.csv",index=False)
        coef.to_csv(out/"training_only_coefficients.csv",index=False)
        oracle.to_csv(out/"held_oracle_diagnostic.csv",index=False)
        forecasts.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        note = out/"receipt.json"
        manifests[str(seed)] = sha_file(FIT/str(seed)/"receipt.json")
        write(note,dict(seed=seed,fit=manifests[str(seed)],updates=0,new_native_denoises=0,new_confirmation_opened=0,
                products={p.name:sha_file(p) for p in out.iterdir() if p!=note}))
        print(seed,"calibrated from disjoint source times",flush=True)
    rows.extend(score(pd.concat(results,ignore_index=True),"all"))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"HELD_TIMES.md"),source=trace,
        fits=manifests,scores={str(s):sha_file(OUT/str(s)/"receipt.json") for s in (42,7,109)},
        products={"paired.csv":sha_file(OUT/"paired.csv")},updates=0,new_native_denoises=0,new_confirmation_opened=0))
    cols = ["seed_set","panel","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("rate==0 & metric=='mse'")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
