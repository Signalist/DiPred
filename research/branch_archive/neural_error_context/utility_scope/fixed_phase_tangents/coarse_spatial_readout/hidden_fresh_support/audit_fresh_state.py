"""Check independent measured issuance, published-anchor parity and artifact integrity."""

import json

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import save, trusted
from fresh_state import ARMS
from issue_fresh_state import issue, prepare
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE, HERE, NESTED, OUT


def run():
    setup()
    torch.set_num_threads(4)
    output=HERE/"audit"
    output.mkdir(exist_ok=True)
    original=trusted(OUT,"physical_leads.csv.gz")
    for f,d in original["code"].items():
        assert filestamp(HERE/f)==d
    assert filestamp(NESTED/"receipt.json")==original["nested"]
    raw=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    keys=["file","boundary","rate","lead"]
    panel=raw.query('role=="held" and checkpoint==384 and arm in @ARMS')
    scans=[]
    for j in sorted(panel.fold.unique()):
        reg=json.loads((NESTED/str(j)/"receipt.json").read_text())
        physical=trusted(OUT/str(j),"leads.csv.gz")
        issue_path=CACHE/reg["predictors"]
        target_path=CACHE/reg["label_archive"]
        aux=CACHE/physical["auxiliary_issue"]
        assert filestamp(aux)==physical["auxiliary_sha256"]
        assert filestamp(issue_path)==reg["predictors_sha256"] and filestamp(target_path)==reg["label_sha256"]
        holds=torch.load(issue_path,map_location="cpu",weights_only=True)["held"]
        target=torch.load(target_path,map_location="cpu",weights_only=True)["held"]
        observed=holds["x"]
        rates=torch.tensor([t["rate"] for t in holds["rows"]])
        batch=dict(observed=observed,native=holds["b"],history=holds["h"],hidden=holds["hidden"],rate=rates)
        aux=OUT/str(j)/"auxiliary"/"outer"
        try:
            prepare(aux,{**batch,"future":torch.empty(0)})
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected future field accepted")
        shared=prepare(aux,batch)
        meta=pd.DataFrame(holds["rows"])[keys[:3]]
        meta=meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,21),len(target)))
        for arm in ARMS:
            weights=OUT/str(j)/arm/"step384.pt"
            forecast=issue(weights,shared,arm)
            mse=(forecast-target).square().mean((1,3,4)).numpy().reshape(-1)
            scans.append(meta.assign(arm=arm,mse=mse))
    current=pd.concat(scans,ignore_index=True)
    same=panel.merge(current,on=[*keys,"arm"],validate="one_to_one")
    assert len(same)==len(panel)==len(current)==64*len(ARMS)*20
    np.testing.assert_allclose(same.mse_x,same.mse_y,atol=1e-9,rtol=5e-6)
    older=HERE.parent/"matched_generator_support"/"strong_hidden_replay"
    trusted(older,"real_physical_leads.csv")
    legacy=pd.read_csv(older/"real_physical_leads.csv")
    v=raw.query('arm=="published_hidden" and role=="held" and checkpoint==384')
    merged=legacy.merge(v,on=keys,validate="one_to_one")
    assert len(merged)==len(legacy)==len(v)
    np.testing.assert_allclose(merged.mse_replayed,merged.mse,atol=1e-9,rtol=4e-6)
    total=0
    for f in HERE.rglob("receipt.json"):
        if f.parent==output:
            continue
        for name in json.loads(f.read_text()).get("products",{}):
            trusted(f.parent,name)
            total+=1
    save(output,code=filestamp(__file__),standalone=filestamp(HERE/"issue_fresh_state.py"),
         published_base_check=len(merged),new_measured_issue_check=len(same),verified_products=total,
         max_measured_score_delta=float((same.mse_x-same.mse_y).abs().max()),
         max_published_score_delta=float((merged.mse_replayed-merged.mse).abs().max()),
         new_native_denoises=0,new_confirmation_opened=0)
    print("Verified correction and base",len(same),len(merged),flush=True)


if __name__=="__main__":
    run()
