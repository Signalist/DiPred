"""Read the pinned near-full source/held references and original legal support."""

import json

import numpy as np
import pandas as pd
import torch

from fit_phase import trusted
from fresh_state import ARMS, FreshResidual, lawful_features
from refit_near import LICENSED, OUT as NEAR
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE, NESTED, OUT as HALF, draw, packet


def load_fold(j):
    old=json.loads((NESTED/str(j)/"receipt.json").read_text())
    high=trusted(LICENSED/str(j),"source_risks.csv")
    base=trusted(HALF/str(j),"leads.csv.gz")
    change=trusted(NEAR/str(j),"leads.csv.gz")
    names=[old["predictors"],old["label_archive"],base["auxiliary_issue"],high["new_reference"]]
    paths=[CACHE/x for x in names]
    assert list(map(filestamp,paths))==change["reference_binding"]
    obs,target,aux,new=(torch.load(q,map_location="cpu",weights_only=True) for q in paths)
    assert new.shape==obs["fitting"]["hidden"].shape
    source={**obs["fitting"],"hidden":new}
    data={role: (fields,target[role],aux[role]) for role,fields in (("fitting",source),("held",obs["held"]))}
    fitted=packet(source,target["fitting"])
    assert len(fitted.obs)==change["source_windows"]
    return data,change


def design(data):
    fields,_,aux=data
    return lawful_features(fields,aux)


def ordered(fields,truth,j,seed):
    view=packet(fields,truth)
    plan=draw(view.meta,384,seed)
    if seed==42:
        declared=pd.read_csv(HALF/str(j)/"draws.csv",header=None).to_numpy()
        np.testing.assert_array_equal(plan,declared)
    return plan


@torch.no_grad()
def replay(j,arm,step,ready):
    path=NEAR/str(j)/arm
    trusted(path,f"step{step}.pt")
    model=FreshResidual().cuda().eval()
    model.load_state_dict(torch.load(path/f"step{step}.pt",map_location="cpu",weights_only=True))
    q,a,s=ready
    cut,carry=ARMS[arm]
    return torch.cat([model(x,b,c,carry)[0].cpu() for x,b,c in zip(q[cut].split(12),a.split(12),s.split(12))])
