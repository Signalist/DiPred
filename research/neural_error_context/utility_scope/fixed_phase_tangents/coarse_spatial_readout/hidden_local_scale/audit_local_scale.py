"""Replay legal inputs, exact measured cases and numeric outcomes at all 20 leads."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF,load_fold
from fit_dynamic import setup
from fit_phase import save,trusted
from issue_boundary import prepare
from issue_local_scale import issue
from run_local_scale import CACHE,HERE,MODES,OUT,PREVIOUS,features
from stage_refinement_fields import filestamp


def packet(fields,ref):
    return {"observed":fields["x"],"native":fields["b"],"history":fields["h"],"hidden":ref,
            "rate":torch.tensor([x["rate"] for x in fields["rows"]])}


def run():
    setup()
    torch.set_num_threads(4)
    note=trusted(OUT,"physical_leads.csv.gz")
    source=trusted(PREVIOUS/"numerical_transfer","registration.csv")
    p=CACHE/source["packet_file"]
    y=CACHE/source["targets_file"]
    assert filestamp(p)==note["old_issue"]==source["packet_sha256"] and filestamp(y)==source["targets_sha256"]
    packets=torch.load(p,map_location="cpu",weights_only=True)
    targets=torch.load(y,map_location="cpu",weights_only=True)
    scores=[]
    factors=[]
    for j in (0,1,2):
        measured,input_note=load_fold(j)
        obs,t,_=measured["held"]
        condition=trusted(OUT/str(j),"draws.csv")
        assert condition["source"]==input_note["reference_binding"]
        candidates={"measured_original":(obs,t,obs["hidden"])}
        for tag,f in packets.items():
            idx,scope=tag.split("/")
            if int(idx)==j:
                candidates[scope]=(f,targets[tag],f["direct"])
        aux=HALF/str(j)/"auxiliary"/"outer"
        for scope,(f,y,ref) in candidates.items():
            shape=packet(f,ref)
            if scope=="measured_original":
                try:
                    prepare({**shape,"truth":y},aux)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Observation gate accepted future velocities")
            ready=features(prepare(shape,aux),condition["normal"])
            ratio=ready[0]["local"][:,48,0].flatten(1).cpu()
            r=pd.DataFrame(f["rows"])[["file","boundary","rate","origin"]]
            factors.append(r.assign(scope=scope,fold=j,reference_scale=condition["normal"],
                                    mean_factor=ratio.mean(1).numpy(),
                                    minimum_clip=ratio.eq(.25).float().mean(1).numpy(),
                                    maximum_clip=ratio.eq(4.).float().mean(1).numpy()))
            r=r.loc[r.index.repeat(20)].reset_index(drop=True).assign(lead=np.tile(range(1,21),len(y)))
            for k in MODES:
                q=issue(OUT/str(j)/k/"step384.pt",ready,k)
                values=(q-y).square().mean((1,3,4)).numpy().flatten()
                scores.append(r.assign(mse=values,scope=scope,arm=k,fold=j))
    data=pd.concat(scores,ignore_index=True)
    old=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False).query('checkpoint==384 and arm in @MODES')
    keys=["file","boundary","origin","rate","scope","arm","fold","lead"]
    joined=data.merge(old,on=keys,validate="one_to_one")
    assert len(joined)==len(data)==len(old)
    np.testing.assert_allclose(joined.mse_x,joined.mse_y,atol=1e-9,rtol=5e-6)
    same=PREVIOUS/"resolution_fit"
    trusted(same,"physical_leads.csv.gz")
    prior=pd.read_csv(same/"physical_leads.csv.gz",low_memory=False).query('checkpoint==384 and role=="held" and arm=="detail_signed"')
    d=data.query('scope=="measured_original" and arm=="global"')
    t=d.merge(prior,on=[i for i in keys if i!="arm"],validate="one_to_one")
    assert len(t)==len(prior)==64*20
    np.testing.assert_allclose(t.mse_x,t.mse_y,atol=1e-9,rtol=5e-6)
    p=HERE/"audit"
    p.mkdir(exist_ok=True)
    pd.concat(factors,ignore_index=True).to_csv(p/"issued_local_factors.csv",index=False)
    save(p,code=filestamp(__file__),inference=filestamp(HERE/"issue_local_scale.py"),
         independently_replayed_leads=len(data),measured_global_control_rows=len(t),
         max_replay_mse_difference=float((joined.mse_x-joined.mse_y).abs().max()),
         max_matched_mse_difference=float((t.mse_x-t.mse_y).abs().max()),new_native_denoises=0,new_confirmation_opened=0)
    print("Verified independently issued physical leads",len(data),"and",len(t),"matched control",flush=True)


if __name__=="__main__":
    run()
