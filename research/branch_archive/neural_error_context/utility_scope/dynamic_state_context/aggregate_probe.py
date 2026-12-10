"""Aggregate seed-matched probe risks over original files."""

from state_probe import HERE, scores

from pathlib import Path

import pandas as pd

from context_data import CASE, SEEDS
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

OUT = HERE/"probe_replication"


def run():
    OUT.mkdir(exist_ok=True)
    rows,receipts = [],{}
    for seed in SEEDS:
        folder = HERE/("probe" if seed==42 else f"probe_{seed}")
        trusted(folder,"risks.csv.gz")
        a = pd.read_csv(folder/"risks.csv.gz")
        rows.append(a.assign(seed=seed))
        receipts[seed] = digest(folder/"receipt.json")
    data = pd.concat(rows,ignore_index=True)
    key = [*CASE,"arm","probe_fold"]
    assert data.groupby(key).seed.nunique().eq(len(SEEDS)).all()
    per_seed = [scores(q).assign(seed=s) for s,q in data.groupby("seed")]
    metrics = [k for k in data if k not in ("seed",*key)]
    mean = data.groupby(key)[metrics].mean().reset_index()
    table = pd.concat([*per_seed,scores(mean).assign(seed="mean_seed")],ignore_index=True)
    table.to_csv(OUT/"paired.csv",index=False)
    mean.to_csv(OUT/"mean_seed_windows.csv.gz",index=False,compression=GZIP)
    save(OUT,replicates=receipts,code=digest(Path(__file__)),scorer=digest(HERE/"state_probe.py"),
         physical_forecasts_ensembled=False,new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    run()
