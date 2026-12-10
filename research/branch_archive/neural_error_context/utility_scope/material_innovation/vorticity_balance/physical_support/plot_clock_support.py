"""Render both metrics from all twenty actual scored forecast leads."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_clock_support import OUT as FIT,ROOT
from run_innovations import read_json

OUT=ROOT/"figures"
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes",frozen_base="Frozen strong point",
            physical="Common physical-time support",frame="Nominal-frame support",mistimed="Mistimed support",
            motion="Observed-motion support",zero_native_total="Independent history support")


def main():
    OUT.mkdir(exist_ok=True)
    sources={"support":(FIT/"screen",LABELS),
             "density":(ROOT/"density",dict(native="Native DiPred",simple_refit="SimpleRes",frozen_base="Frozen strong point",
                        physical="Common-time sparse support",dense="Common-time dense support",dense_absolute="Dense absolute errors",
                        dense_mispaired="Dense errors with reversed timing"))}
    raw=[]
    lineage={}
    for test,(location,labels) in sources.items():
        scores=location/"physical_leads.csv.gz"
        receipt=location/"receipt.json"
        assert read_json(receipt)["products"][scores.name]==sha_file(scores)
        lineage[test]=sha_file(receipt)
        v=pd.read_csv(scores)
        v=v[v.checkpoint.eq(320)&v.arm.isin(labels)]
        for (domain,rate),a in v.groupby(["modality","rate"]):
            frame=a.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack()
            assert list(frame.index)==list(range(1,21)) and set(frame)==set(labels)
            prefix=f"{domain}_rate{rate}" if test=="support" else f"density_{domain}_rate{rate}"
            render(frame,labels,OUT/prefix)
            raw.append(frame.assign(modality=domain,rate=rate,experiment=test).reset_index())
    pd.concat(raw,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    pictures=list(OUT.glob("*.png"))
    assert len(pictures)==16 and all(Image.open(x).size==(1500,600) for x in pictures)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),fit=lineage,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
