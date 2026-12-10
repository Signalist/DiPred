"""Render the complete 20-lead frozen comparison on both actual cadences."""
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from freeze_states import BASE,CALIBRATED,ROOT
from run_innovations import read_json
from score_frozen import OUT as SCORE
from reuse_readout import OUT as READOUT,STEPS

OUT=ROOT/"figures"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes",BASE:"Frozen spatial midpoint",
        CALIBRATED:"Calibrated motion recurrence","motion_parallel":"Matched parallel",
        "motion_history_query":"Matched history query","motion_zero_native":"Independent history",
        "full":"Stronger full-band model","frozen_base":"Frozen strong reference"}


def main():
    OUT.mkdir(exist_ok=True)
    defs={
        "frozen":(SCORE,LABELS),
        "readout":(READOUT,{"native":"Native DiPred","simple_refit":"SimpleRes",
                           "strong_point":"Frozen strong point","recurrent":"Reused recurrent state",
                           "reset":"Same-state reset head","direct":"Matched direct head",
                           "displaced":"Displaced state head"}),
    }
    frames=[]
    sources={}
    for mode,(folder,labels) in defs.items():
        p=folder/"physical_leads.csv.gz"
        note=folder/"receipt.json"
        assert read_json(note)["products"][p.name]==sha_file(p)
        sources[mode]=sha_file(note)
        raw=pd.read_csv(p)
        raw=raw[raw.arm.isin(labels)]
        if mode=="readout":
            raw=raw[raw.checkpoint.eq(STEPS[-1])]
        for (domain,rate),data in raw.groupby(["modality","rate"]):
            table=data.groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
            assert table.index.tolist()==list(range(1,21)) and set(table)==set(labels)
            prefix=f"{domain}_rate{rate}" if mode=="frozen" else f"readout_{domain}_rate{rate}"
            render(table,labels,OUT/prefix)
            frames.append(table.assign(experiment=mode,domain=domain,rate=rate).reset_index())
    pd.concat(frames,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    images=list(OUT.glob("*.png"))
    assert len(images)==16 and all(Image.open(v).size==(1500,600) for v in images)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),sources=sources,
          products={k.name:sha_file(k) for k in OUT.iterdir() if k.name!="receipt.json"}))


if __name__=="__main__":
    main()
