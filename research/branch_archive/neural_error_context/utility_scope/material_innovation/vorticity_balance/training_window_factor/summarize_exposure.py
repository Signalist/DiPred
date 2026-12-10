"""Pair the actual optimizer exposure with frozen-reference source risk."""
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from run_innovations import read_json


HERE = Path(__file__).resolve().parent
PROFILE = HERE.parent/"source_window_density/training_distribution"
SOURCE_COLUMNS = ["observed_common_lag","window_mean_sq","frozen_mse","frozen_dynamic_mse","frozen_mean_mse"]


def load(path, name):
    receipt = read_json(path/"receipt.json")
    file = path/name
    assert sha_file(file)==receipt["products"][name]
    return pd.read_csv(file)


def main():
    fields = ["fold","file","boundary","group","rate"]
    risk = load(PROFILE,"windows.csv")
    assert not risk.duplicated(fields).any()
    result, registered = [],{}
    for seed in (42,7,109):
        path = HERE/"fit"/str(seed)
        w = load(path,"optimizer_exposure.csv")
        registered[str(seed)] = sha_file(path/"receipt.json")
        raw = w.merge(risk[[*fields,*SOURCE_COLUMNS]],on=fields,how="left",validate="many_to_one")
        assert len(raw)==len(w) and not raw[SOURCE_COLUMNS].isna().any().any()
        vals = raw.assign(seed=seed, interior_draw=raw.source.eq("interior")*raw.draws)
        for k in SOURCE_COLUMNS:
            vals[k] *= vals.draws
        grouped = vals.groupby(["seed","fold","file","arm","rate"])[["draws","interior_draw",*SOURCE_COLUMNS]].sum()
        grouped["interior_share"] = grouped.interior_draw/grouped.draws
        grouped[SOURCE_COLUMNS] = grouped[SOURCE_COLUMNS].div(grouped.draws,axis=0)
        result.append(grouped.reset_index())
    summary = pd.concat(result,ignore_index=True)
    out = HERE/"exposure"
    out.mkdir(exist_ok=True)
    summary.to_csv(out/"by_file.csv",index=False)
    totals = summary.groupby(["arm","rate"])[["interior_share",*SOURCE_COLUMNS]].mean().reset_index()
    totals.to_csv(out/"summarized.csv",index=False)
    write(out/"receipt.json",dict(code=sha_file(__file__),profile=sha_file(PROFILE/"receipt.json"),fits=registered,
        products={n:sha_file(out/n) for n in ("by_file.csv","summarized.csv")}))
    print(totals.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
