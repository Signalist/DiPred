"""Render seed and clock matched curves from actual complete physical leads."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from capture_bottleneck import ROOT
from run_innovations import read_json

FIGS=ROOT/"figures"
BASE=dict(native="Native DiPred",simple_refit="SimpleRes",frozen_base="Frozen strong point",full="Archived blend")
LABELS={
    "probe":dict(BASE,physical="Physical-stage readout",deep="Deep activation readout",
                 deep_change="Deep change readout",deep_shift="Displaced deep control"),
    "neural":dict(BASE,zero="No-innovation neural",physical_aug="Physical innovation neural",
                  deep_change="Deep change neural",deep_change_shift="Displaced change neural"),
}


def main():
    FIGS.mkdir(exist_ok=True)
    data=[]
    proofs={}
    for label,labels in LABELS.items():
        fit=ROOT/label
        p=fit/"physical_leads.csv.gz"
        note=fit/"receipt.json"
        assert read_json(note)["products"][p.name]==sha_file(p)
        proofs[label]=sha_file(note)
        raw=pd.read_csv(p)
        raw=raw[raw.arm.isin(labels)]
        raw=raw[raw.regularization.eq(.03)] if label=="probe" else raw[raw.checkpoint.eq(160)]
        for (domain,rate),frame in raw.groupby(["modality","rate"]):
            y=frame.groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
            assert list(y.index)==list(range(1,21)) and set(y)==set(labels)
            render(y,labels,FIGS/f"{label}_{domain}_rate{rate}")
            data.append(y.assign(experiment=label,modality=domain,rate=rate).reset_index())
    pd.concat(data,ignore_index=True).to_csv(FIGS/"curves.csv",index=False)
    images=list(FIGS.glob("*.png"))
    assert len(images)==16 and all(Image.open(p).size==(1500,600) for p in images)
    write(FIGS/"receipt.json",dict(code=sha_file(Path(__file__)),fits=proofs,
          products={p.name:sha_file(p) for p in FIGS.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
