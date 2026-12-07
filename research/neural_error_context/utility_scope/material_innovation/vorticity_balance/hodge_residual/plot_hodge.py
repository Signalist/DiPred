"""Render complete physical curves for the grouped velocity-component screen."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_hodge import OUT,ROOT,STEPS
from run_innovations import read_json

FIGS=ROOT/"figures"
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes",frozen_base="Frozen strong point",
            direct="Matched direct increment",transverse="Transverse increment",gradient="Gradient increment",
            rotated="Rotated controls",zero_native_total="Pure-history transverse")


def main():
    FIGS.mkdir(exist_ok=True)
    fit=OUT/"screen"
    p=fit/"physical_leads.csv.gz"
    q=fit/"receipt.json"
    assert read_json(q)["products"][p.name]==sha_file(p)
    raw=pd.read_csv(p)
    data=[]
    for (domain,rate),frame in raw[raw.checkpoint.eq(STEPS[-1])&raw.arm.isin(LABELS)].groupby(["modality","rate"]):
        values=frame.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack(0)
        assert set(values)==set(LABELS) and list(values.index)==list(range(1,21))
        render(values,LABELS,FIGS/f"{domain}_rate{rate}")
        data.append(values.assign(modality=domain,rate=rate).reset_index())
    pd.concat(data,ignore_index=True).to_csv(FIGS/"curves.csv",index=False)
    images=list(FIGS.glob("*.png"))
    assert len(images)==8 and all(Image.open(p).size==(1500,600) for p in images)
    write(FIGS/"receipt.json",dict(code=sha_file(Path(__file__)),fits=sha_file(q),
          products={p.name:sha_file(p) for p in FIGS.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
