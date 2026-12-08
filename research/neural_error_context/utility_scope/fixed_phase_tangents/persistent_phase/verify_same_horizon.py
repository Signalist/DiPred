"""Check held first-four-frame targets and quantify paired gain differences."""

import json

import pandas as pd

from fit_phase import save, trusted
from run_phase import SEEDS
from score_phase_tangents import boot
from stage_refinement_fields import filestamp
from same_horizon import HERE, OUT


def effect(v):
    return 100*((1-v[...,0]/v[...,1])-(1-v[...,2]/v[...,3]))


def run():
    parts=[]
    for seed in SEEDS:
        for j in range(4):
            p=OUT/str(seed)/str(j)
            note=trusted(p,"leads.csv.gz")
            assert not note["new_native_denoises"] and note["code"]==filestamp(HERE/"same_horizon.py")
            parts.append(pd.read_csv(p/"leads.csv.gz"))
    loc=OUT/"poitiers"
    issue=json.loads((loc/"receipt.json").read_text())
    score=trusted(loc/"score","leads.csv.gz")
    assert not issue["labels_used"] and score["issue"]==filestamp(loc/"receipt.json")
    old=pd.read_csv(loc/"score"/"leads.csv.gz")
    assert len(old)==35*4*2*2*len(SEEDS)
    data=pd.concat((*parts,old),ignore_index=True)
    data=data[data.variant.eq("signed")]
    assert set(data.lead)==set(range(1,5))
    result=[]
    for scope,g in data.groupby("scope"):
        rows=g.groupby(["group","file","seed","task"])[["calibrated","reference"]].mean()
        pair=rows.groupby(["group","file","task"]).mean().unstack("task")
        keys=[(a,b) for b in ("aux","issued") for a in ("calibrated","reference")]
        stats=boot(pair[keys],effect)
        stats.pop("candidate_mse")
        stats.pop("reference_mse")
        result.append(dict(scope=scope,contrast="aux_gain_minus_issued_gain",**stats))
    p=OUT/"assessment"
    p.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(result).to_csv(p/"paired_gap.csv",index=False)
    save(p,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
    print(pd.DataFrame(result).round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
