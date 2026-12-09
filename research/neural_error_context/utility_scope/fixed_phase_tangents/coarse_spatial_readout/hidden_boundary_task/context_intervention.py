"""Swap only the archived forecast suffix while holding the frozen first-two feature fields."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import NEAR, design, load_fold
from decompose import product, table
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from hidden_context import BoundaryReadout, issue
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"context_intervention"
CHANNELS=(*range(5,14),16,17)


@torch.no_grad()
def alternative(q,mode):
    r=q.clone()
    original=q[:,CHANNELS,2:]
    if mode=="reverse_suffix":
        r[:,CHANNELS,2:]=original.flip((2,))
    else:
        r[:,CHANNELS,2:]=q[:,CHANNELS,1:2].expand_as(original)
    assert torch.equal(q[:,:,:2],r[:,:,:2])
    return r


def run():
    setup()
    torch.set_num_threads(4)
    rows=[]
    for j in (0,1,2):
        dataset,_=load_fold(j)
        folder=NEAR/str(j)/"parallel_raw"
        trusted(folder,"step384.pt")
        model=BoundaryReadout().cuda().eval()
        model.load_state_dict(torch.load(folder/"step384.pt",map_location="cpu",weights_only=True))
        for role,data in dataset.items():
            fields,y,_=data
            q,a,s=design(data)
            with torch.no_grad():
                base=issue(model,q["raw"],a,s,"global")
                chunk=q["raw"][:4]
                z=model.encode(chunk)
                for mode in ("identity","reverse_suffix","hold_lead_two"):
                    turn=q["raw"] if mode=="identity" else alternative(q["raw"],mode)
                    torch.testing.assert_close(model.encode(turn[:4])[:,:,:1],z[:,:,:1],atol=0,rtol=0)
                    point=issue(model,turn,a,s,"global")
                    delta=point-base
                    stats=dict(mse=product(y-point,y-point),received_difference=product(delta,delta),
                               anchor_mse=product(y-fields["hidden"],y-fields["hidden"]))
                    rows.append(table(fields["rows"],stats,role,j,"parallel_raw",384,mode))
    data=pd.concat(rows,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    keys=["role","component","lead"]
    values=["mse","received_difference","anchor_mse"]
    score=data.groupby([*keys,"file"],as_index=False)[values].mean().groupby(keys,as_index=False)[values].mean()
    score.to_csv(OUT/"file_equal.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"CONTEXT_PROTOCOL.md"),source=filestamp(NEAR/"receipt.json"),
         saved_first_two_queries=True,verified_first_encoder=True,new_native_denoises=0,new_confirmation_opened=0)
    print(score.query('role=="held" and lead<=3').to_string(index=False),flush=True)


if __name__=="__main__":
    run()
