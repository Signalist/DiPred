"""Render every actual lead for the two matched learning tests."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from condition_issue import ROOT
from run_innovations import read_json

OUT=ROOT/"figures"
NAMES=dict(native="Native DiPred",simple_refit="SimpleRes",aligned="Aligned condition response",
           motion="Observed motion response",point_change="Final-field difference",
           frozen_history="Strong history",zero_native="Matched zero Native")


def main():
    OUT.mkdir(exist_ok=True)
    collection=[]
    inputs={key:ROOT/key/"receipt.json" for key in ("screen_42","dynamic_action")}
    for key,receipt in inputs.items():
        src=receipt.parent/"physical_leads.csv.gz"
        assert read_json(receipt)["products"][src.name]==sha_file(src)
        values=pd.read_csv(src)
        values=values[values.checkpoint.eq(values.checkpoint.max())&values.arm.isin(NAMES)]
        for rate,rows in values.groupby("rate"):
            leads=rows.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack()
            assert leads.index.to_list()==list(range(1,21)) and set(leads)==set(NAMES)
            render(leads,NAMES,OUT/f"{key}_rate{rate}")
            collection.append(leads.assign(experiment=key,rate=rate).reset_index())
    pd.concat(collection,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    drawings=list(OUT.glob("*.png"))
    assert len(drawings)==8 and all(Image.open(p).size==(1500,600) for p in drawings)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),scores={k:sha_file(v) for k,v in inputs.items()},
           products={x.name:sha_file(x) for x in OUT.iterdir() if x.name!="receipt.json"}))


if __name__=="__main__":
    main()
