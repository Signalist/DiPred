"""Draw every native lead of the frozen strict-history comparison."""

from pathlib import Path

import pandas as pd

from analyze_alignment import render
from kinematics_data import digest
from run_factorial import HERE
from run_innovations import read_json,write
from score_factorial import LABELS

ROOT=HERE/"transfer"


def main():
    stamp=read_json(ROOT/"receipt.json")
    name="physical_leads.csv.gz"
    assert stamp["products"][name]==digest(ROOT/name)
    data=pd.read_csv(ROOT/name,usecols=["file","rate","cell","arm","seed","lead","mse"])
    primary=data.loc[data.arm.eq("history") & data.cell.ne("baseline")].assign(
        method=lambda d:d.cell)
    refs=data.loc[data.cell.eq("baseline") & data.arm.isin(LABELS)].assign(
        method=lambda d:d.arm)
    joined=pd.concat((primary,refs),ignore_index=True)
    byfile=joined.groupby(["file","rate","method","lead"]).mse.mean()
    curves=byfile.groupby(level=["rate","method","lead"]).mean().reset_index()
    dest=ROOT/"figures"
    dest.mkdir(exist_ok=True)
    curves.to_csv(dest/"curves.csv",index=False)
    for rate,group in curves.groupby("rate"):
        t=group.pivot(index="lead",columns="method",values="mse")
        assert list(t.index)==list(range(1,21))
        render(t,{k:v for k,v in LABELS.items() if k in t.columns},dest/f"rate{rate}")
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),transfer=digest(ROOT/"receipt.json"),
         artifacts={p.name:digest(p) for p in sorted(dest.iterdir()) if p.suffix in (".csv",".png")}))
    print("Drawn four curves from all 20 native leads",flush=True)


if __name__=="__main__":
    main()
