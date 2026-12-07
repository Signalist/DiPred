"""Render physical lead curves from the scored fields without interpolation."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from load_signal import ROOT
from run_innovations import read_json

OUT=ROOT/"figures"
LABELS={
    "native":"Native DiPred","simple_refit":"SimpleRes","ordinary_ridge":"Frozen ridge",
    "frozen_history":"Strong history","zero_native":"Zero-Native retrain","signed":"Signed backtests",
    "native_supported":"Local readout","source_scalar":"Source-fitted scalar",
}


def plot(folder, terms, label):
    path=folder/"physical_leads.csv.gz"
    proof=read_json(folder/"receipt.json")
    assert proof["products"][path.name]==sha_file(path)
    frame=pd.read_csv(path)
    if "checkpoint" in frame:
        frame=frame[frame.checkpoint.eq(320)]
    frame=frame[frame.arm.isin(terms)]
    all_curves=[]
    scopes=frame.groupby("rate") if "rate" in frame else (("external",frame),)
    for cadence,current in scopes:
        means=current.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack()
        assert means.index.to_list()==list(range(1,21)) and set(means)==set(terms)
        render(means,{a:LABELS[a] for a in terms},OUT/f"{label}_{cadence}")
        all_curves.append(means.assign(panel=label,rate=cadence).reset_index())
    return pd.concat(all_curves,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    sources={
        "attention_pilot":("native","simple_refit","ordinary_ridge","frozen_history","zero_native","signed"),
        "block_utility":("native","simple_refit","ordinary_ridge","frozen_history","native_supported","source_scalar"),
        "scalar_transfer":("native","simple_refit","ordinary_ridge","frozen_history","source_scalar"),
    }
    combined=pd.concat([plot(ROOT/k,terms,k) for k,terms in sources.items()],ignore_index=True)
    combined.to_csv(OUT/"curves.csv",index=False)
    pngs=list(OUT.glob("*.png"))
    assert len(pngs)==10 and all(Image.open(p).size==(1500,600) for p in pngs)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),
           source={k:sha_file(ROOT/k/"receipt.json") for k in sources},
           products={x.name:sha_file(x) for x in OUT.iterdir() if x.name!="receipt.json"}))


if __name__=="__main__":
    main()
