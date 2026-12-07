"""Plot all twenty physical leads for each measured cadence."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from issue_history_response import ROOT
from run_innovations import read_json

OUT=ROOT/"figures"
COHORTS={
    "fit":dict(native="Native DiPred",simple_refit="SimpleRes",fixed_history="Strong history",zero_native="Matched zero Native",
               native_response="Condition response",point_response="Final-field response",mistimed_response="Mistimed response"),
    "point":dict(native="Native DiPred",simple_refit="SimpleRes",fixed_history="Strong history",zero_native="Matched zero Native",
                 point_full="Full final-field response",point_mean="Window mean only",point_dynamic="Window dynamics only")
}


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    receipts={}
    for src, labels in COHORTS.items():
        folder=ROOT/src
        receipt=folder/"receipt.json"
        raw=folder/"physical_leads.csv.gz"
        assert read_json(receipt)["products"][raw.name]==sha_file(raw)
        receipts[src]=sha_file(receipt)
        b=pd.read_csv(raw)
        use=b[b.checkpoint.eq(b.checkpoint.max()) & b.arm.isin(labels)]
        for rate,q in use.groupby("rate"):
            x=q.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
            assert x.index.to_list()==list(range(1,21)) and set(x)==set(labels)
            render(x,labels,OUT/f"{src}_rate{rate}")
            records.append(x.assign(rate=rate,experiment=src).reset_index())
    pd.concat(records,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    pictures=list(OUT.glob("*.png"))
    assert len(pictures)==8 and all(Image.open(p).size==(1500,600) for p in pictures)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),scores=receipts,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
