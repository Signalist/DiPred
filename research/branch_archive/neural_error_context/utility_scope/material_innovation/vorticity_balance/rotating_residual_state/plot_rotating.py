"""Plot actual complete physical leads at each of the two registered cadences."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_rotating import FIXED,OUT as FIT,ROOT,STEPS
from run_innovations import read_json

OUT=ROOT/"figures"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes",FIXED:"Frozen strong point","k4":"Rotating four-state",
        "k1":"Rotating one-state","parallel":"Matched parallel","rotate_input":"Rotated-input control",
        "history":"Independent history state"}


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--outer",action="store_true")
    args=q.parse_args()
    out=ROOT/"outer_figures" if args.outer else OUT
    out.mkdir(exist_ok=True)
    p=(ROOT/"outer_fit" if args.outer else FIT/"screen")/"physical_leads.csv.gz"
    stamp=p.parent/"receipt.json"
    assert read_json(stamp)["products"][p.name]==sha_file(p)
    raw=pd.read_csv(p)
    raw=raw[raw.checkpoint.eq(STEPS[-1])&raw.arm.isin(LABELS)]
    curves=[]
    for (domain,rate),q in raw.groupby(["modality","rate"]):
        v=q.groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
        assert set(v)==set(LABELS) and v.index.tolist()==list(range(1,21))
        render(v,LABELS,out/f"{domain}_rate{rate}")
        curves.append(v.assign(modality=domain,rate=rate).reset_index())
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    files=list(out.glob("*.png"))
    assert len(files)==8 and all(Image.open(f).size==(1500,600) for f in files)
    write(out/"receipt.json",dict(code=sha_file(Path(__file__)),fits=sha_file(stamp),
          products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
