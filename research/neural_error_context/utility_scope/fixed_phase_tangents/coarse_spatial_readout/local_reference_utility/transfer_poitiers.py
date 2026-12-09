"""Replay the calibrated measured heads on the already opened old PIV facility."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

import issue_local
import strong_measured as ref


HERE=Path(__file__).resolve().parent
OUT=HERE/"poitiers_transfer"
SEEDS=(42,7,109)
FOLD=3
ARCHIVE=ref.PREVIOUS/"independent_cylinder"
PREVIOUS=ref.PREVIOUS/"measured_source_transfer"/"poitiers_replay"


def read(p):
    return json.loads(p.read_text())




def paired(rows):
    r=rows.assign(first=rows.mse.where(rows.lead.eq(1)),early5=rows.mse.where(rows.lead.le(5)),
                  late5=rows.mse.where(rows.lead.ge(16)))
    mets=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4")
    out=[]
    for seed,q in ((0,r),*r.groupby("seed")):
        f=files(q,["arm"],mets)
        for metric in mets:
            s=f[metric].unstack("arm")
            for a in ref.MODES:
                for b in ("direct_raw","direct_shifted","frozen_direct","ordinary_ridge","expanded_motion"):
                    if a!=b and b in s:
                        out.append(dict(seed=seed,metric=metric,arm=a,reference=b,**boot(s[[a,b]],gain)))
    return pd.DataFrame(out)


def run():
    setup()
    torch.set_num_threads(4)
    ident=read(ARCHIVE/"issue.json")
    registration=ARCHIVE/"registration.json"
    tag=filestamp(registration)[:20]
    local=Path(os.environ.get("DIPRED_INDEPENDENT_CYLINDER_CACHE","/tmp/dipred-independent-cylinder-v1"))
    fields=local/f"{tag}-issued.pt"
    assert filestamp(fields)==ident["issued_tensor"] and not ident["labels_read"]
    raw=torch.load(fields,map_location="cpu",weights_only=False)
    assert "y" not in raw
    anchor_note=read(HERE/"poitiers_reference"/"receipt.json")
    cache=local/anchor_note["cache"]
    assert filestamp(cache)==anchor_note["sha256"] and anchor_note["original_issue"]==filestamp(ARCHIVE/"issue.json")
    assert anchor_note["new_native_denoises"]==anchor_note["future_values_read"]==0
    # This tensor bundle is locally issued and SHA-verified above. The legacy
    # serialization also contains the original scalar unit-conversion factor.
    frozen=torch.load(cache,map_location="cpu",weights_only=False)
    x,b,h,anchor,measured_only=[frozen[k] for k in ("observed","native","history","anchor","measured_only")]
    ratio=frozen["velocity_ratio"]
    stamp=anchor_note["frozen_model"]
    meta=pd.DataFrame(raw["rows"]).assign(rate=2,boundary=lambda r:r.origin,actual_dt_s=.10,source_equivalent_dt_s=.036)
    assert len(meta)==35 and meta.file.nunique()==5 and not meta.duplicated(["file","origin"]).any()
    helper=Support()
    payload=dict(observed=x,rate=torch.full((len(x),),2),native=b,history=h,anchor=anchor)
    issued={}
    weights={}
    for seed in SEEDS:
        root=ref.OUT/str(FOLD) if seed==42 else ref.OUT/"replication"/str(seed)/str(FOLD)
        for arm in ref.MODES:
            folder=root/arm
            trusted(folder,"step384.pt")
            w=folder/"step384.pt"
            weights[f"{seed}/{arm}"]=filestamp(w)
            issued[seed,arm]=issue_local.issue(w,arm,payload,helper)/ratio
    # Lock every test prediction before reading the independently stored target.
    OUT.mkdir(exist_ok=True)
    local_issue=local/f"local-strong-reference-{tag}.pt"
    torch.save(issued,local_issue)
    forecast_lock=filestamp(local_issue)
    used=read(ARCHIVE/"target.json")
    physical=local/f"{tag}-labels.pt"
    assert used["issue"]==filestamp(ARCHIVE/"issue.json") and used["labels"]==filestamp(physical)
    targets=torch.load(physical,map_location="cpu",weights_only=True)
    y=targets["y"]
    mask=targets["mask"][:,None]
    continuation=anchor/ratio
    pinned=trusted(PREVIOUS,"physical_leads.csv.gz")
    scores=pd.read_csv(PREVIOUS/"physical_leads.csv.gz")
    keys=["file","origin","lead"]
    expected=scores[scores.arm.eq("expanded_blank")&scores.seed.eq(42)]
    frozen=long_rows(meta,42,"poitiers","frozen_direct",measures(y,continuation,mask,continuation,continuation-continuation))
    parity=frozen.merge(expected,on=keys,validate="one_to_one")
    assert len(parity)==len(frozen)==len(expected)
    np.testing.assert_allclose(parity.mse_x,parity.mse_y,atol=2e-8,rtol=8e-6)
    results=[]
    for seed in SEEDS:
        point={"native":raw["shared"]["native"],"simple_refit":raw["shared"]["simple_refit"],
               "ordinary_ridge":raw["shared"]["ordinary_ridge"],"frozen_direct":continuation,
               "frozen_measured":measured_only/ratio,**{k:issued[seed,k] for k in ref.MODES}}
        for arm,v in point.items():
            results.append(long_rows(meta,seed,"poitiers",arm,measures(y,v,mask,continuation,v-continuation)))
    results.append(scores[scores.arm.eq("expanded_motion")].assign(scope="poitiers",rate=2))
    rows=pd.concat(results,ignore_index=True)
    rows.to_csv(OUT/"leads.csv.gz",compression=GZIP,index=False)
    result=paired(rows)
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),weights=weights,reference=stamp,issued=forecast_lock,
         previous_scores=filestamp(PREVIOUS/"receipt.json"),observations=filestamp(ARCHIVE/"issue.json"),
         truth=used["labels"],max_frozen_parity_error=float((parity.mse_x-parity.mse_y).abs().max()),
         source_equivalent_dt_s=.036,actual_dt_s=.10,windows=len(y),files=meta.file.nunique(),
         new_native_denoises=0,new_confirmation_opened=0,updates=0)
    print(result.query('seed==0 and metric=="mse"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
