"""Render complete physical curves from the actual evaluation leads."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_phase_residual import OUT as FIT,ROOT
from free_phase_fit import OUT as FREE
from run_innovations import read_json

FIGS=ROOT/"figures"
BASE=dict(native="Native DiPred",simple_refit="SimpleRes",frozen_base="Frozen strong point",
           native_phase="DiPred phase rotation",radial="Magnitude control",zero_native_total="Pure-history phase")
SPECS={"donor":(FIT/"screen",dict(BASE,shifted_phase="Shifted donor phase")),
       "free":(FREE,dict(BASE,free_native="Learned common phase",free_history_total="Pure-history learned phase",
                        free_radial="Learned common magnitude"))}


def main():
    FIGS.mkdir(exist_ok=True)
    data=[]
    used={}
    for test,(root,labels) in SPECS.items():
        p=root/"physical_leads.csv.gz"
        q=root/"receipt.json"
        assert read_json(q)["products"][p.name]==sha_file(p)
        used[test]=sha_file(q)
        all_rows=pd.read_csv(p)
        rows=all_rows[all_rows.checkpoint.eq(320)&all_rows.arm.isin(labels)]
        for (domain,rate),frame in rows.groupby(["modality","rate"]):
            values=frame.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
            assert set(values)==set(labels) and list(values.index)==list(range(1,21))
            render(values,labels,FIGS/f"{test}_{domain}_rate{rate}")
            data.append(values.assign(modality=domain,rate=rate,experiment=test).reset_index())
    pd.concat(data,ignore_index=True).to_csv(FIGS/"curves.csv",index=False)
    images=list(FIGS.glob("*.png"))
    assert len(images)==16 and all(Image.open(p).size==(1500,600) for p in images)
    write(FIGS/"receipt.json",dict(code=sha_file(Path(__file__)),fits=used,
          products={p.name:sha_file(p) for p in FIGS.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
