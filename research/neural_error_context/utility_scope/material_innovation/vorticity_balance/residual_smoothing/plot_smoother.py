"""Write physical MSE and Native-relative curves for all actual forecast leads."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_smoother import OUT as FIT,ROOT
from run_innovations import read_json
from strong_numeric import OUT as STRONG

OUT=ROOT/"figures"
LABELS=dict(native="Native DiPred",simple_refit="SimpleRes",frozen_mean="Frozen mean centre",
            bidirectional="Bidirectional state",causal="Causal state",parallel="Global parallel",
            zero_native="No Native dynamic input",full="Archived full-band",strict_full="Archived X-only")


def main():
    OUT.mkdir(exist_ok=True)
    all_values=[]
    identities={}
    locations={"mixed":FIT/"mixed","measured":FIT/"measured","strong_numeric":STRONG}
    for model,folder in locations.items():
        p=folder/"physical_leads.csv.gz"
        r=folder/"receipt.json"
        assert sha_file(p)==read_json(r)["products"][p.name]
        identities[model]=sha_file(r)
        frame=pd.read_csv(p)
        z=frame[frame.checkpoint.eq(frame.checkpoint.max())&frame.arm.isin(LABELS)]
        for (dom,rate),bucket in z.groupby(["modality","rate"]):
            rows=bucket.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack()
            assert rows.index.to_list()==list(range(1,21)) and set(rows)==set(LABELS)
            render(rows,LABELS,OUT/f"{model}_{dom}_rate{rate}")
            all_values.append(rows.assign(modality=dom,rate=rate,training=model).reset_index())
    pd.concat(all_values,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    images=list(OUT.glob("*.png"))
    assert len(images)==24 and all(Image.open(p).size==(1500,600) for p in images)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),scores=identities,
            products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
