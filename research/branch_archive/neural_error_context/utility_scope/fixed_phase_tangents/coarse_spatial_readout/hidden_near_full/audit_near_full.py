"""Verify exact held-reference identity and standalone refit measured predictions."""

import json

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import save, trusted
from issue_fresh_state import issue, prepare
from refit_near import ARMS, CACHE, HALF, HERE, LICENSED, NESTED, OUT
from stage_refinement_fields import filestamp


def run():
    setup()
    torch.set_num_threads(4)
    lock=trusted(OUT,"physical_leads.csv.gz")
    assert lock["code"]==filestamp(HERE/"refit_near.py") and lock["reference"]==filestamp(LICENSED/"receipt.json")
    data=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False).query('role=="held" and checkpoint==384')
    score0=pd.read_csv(HALF/"physical_leads.csv.gz",low_memory=False).query(
        'role=="held" and checkpoint==384 and arm=="published_hidden"')
    keys=["file","rate","boundary","lead"]
    base=data.query('arm=="published_hidden"').merge(score0,on=keys,validate="one_to_one")
    assert len(base)==len(score0)==1280
    np.testing.assert_allclose(base.mse_x,base.mse_y,rtol=1e-7,atol=2e-10)
    samples=[]
    actual_source=[]
    for j in (0,1,2):
        ref=json.loads((NESTED/str(j)/"receipt.json").read_text())
        path=CACHE/ref["predictors"]
        check=CACHE/ref["label_archive"]
        assert filestamp(path)==ref["predictors_sha256"] and filestamp(check)==ref["label_sha256"]
        inputs=torch.load(path,map_location="cpu",weights_only=True)["held"]
        target=torch.load(check,map_location="cpu",weights_only=True)["held"]
        source=torch.load(path,map_location="cpu",weights_only=True)["fitting"]
        truth=torch.load(check,map_location="cpu",weights_only=True)["fitting"]
        info=trusted(LICENSED/str(j),"source_risks.csv")
        admitted=CACHE/info["new_reference"]
        assert filestamp(admitted)==info["new_reference_sha256"]
        new_anchor=torch.load(admitted,map_location="cpu",weights_only=True)
        assert torch.equal(new_anchor[:,:,0],source["hidden"][:,:,0])
        geometry=pd.DataFrame(source["rows"])[keys[:-1]]
        geometry=geometry.loc[geometry.index.repeat(20)].reset_index(drop=True)
        geometry=geometry.assign(lead=np.tile(np.arange(1,21),len(truth)),fold=j)
        for role,z in (("half",source["hidden"]),("near_full",new_anchor)):
            loss=(truth-z).square().mean((1,3,4)).flatten().numpy()
            actual_source.append(geometry.assign(role=role,mse=loss))
        meta=pd.DataFrame(inputs["rows"])[keys[:-1]]
        meta=meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(np.arange(1,21),len(target)))
        rates=torch.tensor([r["rate"] for r in inputs["rows"]])
        legal=dict(observed=inputs["x"],native=inputs["b"],history=inputs["h"],hidden=inputs["hidden"],rate=rates)
        features=prepare(HALF/str(j)/"auxiliary"/"outer",legal)
        for arm in ARMS:
            z=issue(OUT/str(j)/arm/"step384.pt",features,arm)
            loss=(z-target).square().mean((1,3,4)).flatten().numpy()
            samples.append(meta.assign(arm=arm,mse=loss))
    replay=pd.concat(samples,ignore_index=True)
    released=data[data.arm.isin(ARMS)]
    matched=released.merge(replay,on=[*keys,"arm"],validate="one_to_one")
    assert len(matched)==len(released)==len(replay)==5120
    np.testing.assert_allclose(matched.mse_x,matched.mse_y,rtol=5e-6,atol=1e-9)
    out=HERE/"audit"
    out.mkdir(exist_ok=True)
    pd.concat(actual_source,ignore_index=True).to_csv(out/"source_physical_leads.csv",index=False)
    verified=0
    for p in HERE.rglob("receipt.json"):
        if p.parent==out:
            continue
        for name in json.loads(p.read_text()).get("products",{}):
            trusted(p.parent,name)
            verified+=1
    save(out,code=filestamp(__file__),previous_strong_leads=len(base),independently_reissued=len(matched),
         maximum_replay_difference=float((matched.mse_x-matched.mse_y).abs().max()),
         maximum_published_csv_difference=float((base.mse_x-base.mse_y).abs().max()),verified_products=verified,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Near-full reference, realistic issue and controls verified",len(matched),flush=True)


if __name__=="__main__":
    run()
