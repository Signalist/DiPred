"""Complete the source-original exclusions required for the stronger history anchor."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from blend_data import HERE, load_issued
from blend_state_model import build
from fit_blend import constants, draws, fit_one
from fit_dynamic import setup
from fit_history_action import history_batch
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from learned_reliability import OUT as RELIABILITY

OUT=HERE/"nested_pair_bank"
SEED=42


def run():
    setup()
    OUT.mkdir(exist_ok=True)
    rows,fields,stamp=load_issued("source")
    p=build(fields)
    h=history_batch(fields)
    y=fields["y"].cuda()
    previous={}
    for j in range(4):
        root=RELIABILITY/"nested"/str(j)
        receipt=trusted(root,"definition.json")
        spec=json.loads((root/"definition.json").read_text())
        left,right=sorted((spec["reliability_train_fold"],spec["holdout_fold"]))
        assert (left,right) not in previous and spec["source"]==stamp
        for name in ("point_signed","point_history"):
            for step in (240,480):
                trusted(root/name,f"step{step}.pt")
        previous[left,right]=root
    bank={}
    updates=0
    for left,right in combinations(range(4),2):
        name=f"{left}_{right}"
        if (left,right) in previous:
            folder=previous[left,right]
            bank[name]=dict(path=str(folder.relative_to(HERE)),receipt=digest(folder/"receipt.json"),reused=True)
            continue
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        training=np.flatnonzero(~rows.fold.isin((left,right)))
        assert rows.iloc[training].fold.nunique()==2
        schedule=draws(rows,training,SEED)
        assert not np.isin(rows.fold.iloc[schedule.flatten()],(left,right)).any()
        w,risk=constants(rows,p,y,training)
        pd.DataFrame(dict(step=np.repeat(np.arange(1,len(schedule)+1),8),source_index=schedule.flatten())
                     ).to_csv(folder/"draws.csv.gz",index=False,compression=GZIP)
        spec=folder/"definition.json"
        write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"NEXT_HISTORY_ANCHOR.md"),source=stamp,
                        excluded=[left,right],seed=SEED,draw=digest(folder/"draws.csv.gz"),scales=risk))
        models={}
        for model,packet in (("point_signed",p),("point_history",h)):
            fit_one(folder/model,packet,y,w,schedule,"signed",SEED,digest(spec))
            models[model]=digest(folder/model/"receipt.json")
        save(folder,definition=digest(spec),fits=models,excluded=[left,right],updates=2*len(schedule),
             seed=SEED,new_native_denoises=0,new_confirmation_opened=0)
        bank[name]=dict(path=str(folder.relative_to(HERE)),receipt=digest(folder/"receipt.json"),reused=False)
        updates+=2*len(schedule)
        print(name,"completed missing pair",flush=True)
    assert len(bank)==6 and updates==1920
    write(OUT/"index.json",bank)
    save(OUT,code=digest(Path(__file__)),source=stamp,pairs=6,updated_heads=4,updates=updates,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
