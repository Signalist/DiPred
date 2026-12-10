"""Bind both frozen predictions to the already issued common Native trajectories."""

from pathlib import Path

import pandas as pd
import torch

from fit_conditional_writes import OUT as ADDITIVE,predict
from fit_dynamic import setup
from fit_phase import trusted
from kinematics_data import digest
from piv_bridge import common,frozen_io_tag
from split_field_net import inputs

from stage_refinement_fields import OUT,SEEDS,FOLDS,atomic_bank,filestamp,trusted_bank


@torch.inference_mode()
def run():
    setup()
    z,data=trusted_bank("issue")
    assert not data["future_values_read"] and data["new_native_denoises"]==4*len(z["rows"])
    assert data["native_steps"]==[99,66,33,0]
    rows=pd.DataFrame(z["rows"])
    lifted=common(rows,z["raw"])
    views=frozen_io_tag(lifted)
    add,ids={},{}
    for fold in FOLDS:
        v=views[str(fold)]
        x=inputs(lifted["x"],lifted["signed"],lifted["rate"],v["h"],lifted["native"],v["h"],v["centre"])
        for s in SEEDS:
            k=f"{s}/{fold}"
            path=ADDITIVE/str(s)/str(fold)/"local_additive"/"step1440.pt"
            trusted(path.parent,path.name)
            f,_,_=predict(x,"local_additive",path)
            add[k]=f.cpu()
            ids[k]=digest(path)
    atomic_bank("predictions",dict(rows=z["rows"],raw=lifted,specialist=z["specialist"],additive=add),
                issue=filestamp(OUT/"issue.json"),future_values_read=False,weights=ids,
                windows=len(z["rows"]),common_native_trajectories=True,new_native_denoises=0)
    print("All frozen additive/specialist pair fields recorded",len(z["rows"]),flush=True)


if __name__=="__main__":
    run()
