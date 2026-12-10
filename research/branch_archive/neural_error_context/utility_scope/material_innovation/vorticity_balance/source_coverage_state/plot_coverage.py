"""Render physical MSE and Native-relative correction for all true 20-lead strata."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_coverage import OUT as FIT,STEPS
from prepare_coverage import ROOT
from run_innovations import read_json

OUT=ROOT/"figures"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_logit":"Archived logit combination",
        "native_direct":"Fresh full-source direct","narrow/k4":"Narrow-source recurrent",
        "broad/k4":"Broad-source recurrent","broad/parallel":"Broad-source parallel",
        "broad/rotate_input":"Broad-source rotated-input","broad/history":"Broad-source zero Native"}


def main():
    OUT.mkdir(exist_ok=True)
    p=FIT/"physical_leads.csv.gz"
    receipt=FIT/"receipt.json"
    assert read_json(receipt)["products"][p.name]==sha_file(p)
    raw=pd.read_csv(p)
    raw=raw[raw.checkpoint.eq(STEPS[-1])].copy()
    raw["label"]=raw.arm.where(raw.scope.eq("reference"),raw.scope+"/"+raw.arm)
    data=[]
    for (domain,rate),a in raw[raw.label.isin(LABELS)].groupby(["domain","rate"]):
        z=a.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
        assert z.index.tolist()==list(range(1,21)) and set(z)==set(LABELS)
        render(z,LABELS,OUT/f"{domain}_rate{rate}")
        data.append(z.assign(domain=domain,rate=rate).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    files=list(OUT.glob("*.png"))
    assert len(files)==18 and all(Image.open(p).size==(1500,600) for p in files)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),fit=sha_file(receipt),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
