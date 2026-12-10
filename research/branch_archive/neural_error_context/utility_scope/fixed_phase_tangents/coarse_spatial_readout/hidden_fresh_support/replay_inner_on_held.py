"""Issue the honest inner hidden weights on the same original held cases."""

import json

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from crosslead_hidden import indexed_fields, model_inputs, normalize
from data_band import MatchedWindows
from fit_hidden import FOLDS, load, matched_ids, prediction, read_fields
from fit_horizon_state import save_receipt
from hidden_cache import HiddenArchive, tensor_keys
from prepare_nested_hidden import CACHE, HERE, OUT as NESTED, exclusion


OUT=HERE/"anchor_stress"
STEP=960


def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a0=MatchedWindows()
    archive=HiddenArchive()
    info={}
    sites=[]
    for j,_ in enumerate(FOLDS):
        source,_,panels,schedule,*_=a0.fold(j)
        available=np.asarray(matched_ids(schedule,len(source.data["rows"]))["measured"])
        current=source.data["rows"].iloc[available].reset_index(drop=True)
        held=next(p for p in panels if p.scope=="measured_original")
        note=json.loads((NESTED/str(j)/"receipt.json").read_text())
        legal=CACHE/note["predictors"]
        assert sha_file(legal)==note["predictors_sha256"]
        packet=torch.load(legal,map_location="cpu",weights_only=True)["held"]
        assert tensor_keys(held.data["x"])==[r["digest"] for r in packet["rows"]]
        baseline=read_fields(held,archive)
        for index,(fit,_) in enumerate(exclusion(source,available,current)):
            ins=available[fit].tolist()
            loc=NESTED/str(j)/f"inner{index}"
            settings=note["inner"][index]
            assert sha_file(loc/f"step{STEP}.pt")==settings["weight"]
            assert len(ins)==settings["fit_windows"] and sorted(map(int,current.iloc[fit].group.unique()))==settings["fit_groups"]
            scale=normalize(indexed_fields(read_fields(source,archive,ins)))
            cues=model_inputs(baseline,scale)["hidden_aligned"]
            model=load(loc,STEP)
            update,_,_=prediction(model,cues,"hidden_aligned")
            field=held.base().cpu()+update
            info[f"{j}/{index}"]=field
            sites.append(dict(fold=j,inner=index,fit=len(ins),held=len(field),weight=settings["weight"],
                              observation_reference=note["predictors_sha256"]))
        print("Issued two inner hidden anchors on original held fold",j,flush=True)
    loc=CACHE/"strict-inner-anchors-on-published-held.pt"
    torch.save(info,loc)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(sites).to_csv(OUT/"inner_reference_rows.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(HERE/"ANCHOR_STRESS.md"),
                 source=sha_file(NESTED/"receipt.json"),archive=loc.name,issued=sha_file(loc),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
