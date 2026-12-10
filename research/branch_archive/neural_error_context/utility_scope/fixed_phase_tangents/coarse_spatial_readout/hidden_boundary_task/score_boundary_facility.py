"""Replay frozen measured detail coefficients on the old masked real-facility records."""

from pathlib import Path

import pandas as pd
import torch

from boundary_data import HALF
from fit_dynamic import setup
from fit_phase import GZIP, save
from innovation_assay import long_rows, measures
from issue_boundary import SCHEMES,prepare,read
from score_boundary_transfer import ARMS,SEEDS,experiment,freeze
from score_innovation_assay import files
from score_phase_tangents import boot,gain
from stage_refinement_fields import filestamp
from support_utility import past_fields,truths
from train_fresh_state import CACHE


HERE=Path(__file__).resolve().parent
OUT=HERE/"facility_transfer"


def run():
    setup()
    torch.set_num_threads(4)
    lock=freeze()
    raw,a,_,mask_note,refnote=past_fields()
    n=len(a["observed"])
    velocity=float(a["velocity_ratio"])
    rate=torch.full((n,),2)
    legal=dict(observed=a["observed"],native=a["native"],history=a["history"],hidden=a["anchor"],rate=rate)
    ridge=raw["shared"]["ordinary_ridge"]
    direct=legal["hidden"]/velocity
    static=dict(frozen_direct=direct,ordinary_ridge=ridge,native=raw["shared"]["native"],
                simple_refit=raw["shared"]["simple_refit"])
    predictions={}
    for j in (0,1,2):
        prepared=prepare(legal,HALF/str(j)/"auxiliary"/"outer")
        transform=SCHEMES["resolution"][2]
        d=transform(prepared)
        f,_,support=prepared
        r=transform(({**f,"hidden":ridge*velocity},None,support))
        for seed in SEEDS:
            base=experiment(seed)/str(j)
            measured={k:read(base/k/"step384.pt",d,"resolution",k)/velocity for k in ARMS}
            measured["ridge_detail_signed"]=read(base/"detail_signed"/"step384.pt",r,"resolution","detail_signed")/velocity
            predictions[j,seed]=measured
        print("Issued old-facility detail",j,len(rate),flush=True)
    packed=CACHE/"boundary-old-facility-frozen-detail-predictions.pt"
    torch.save(predictions,packed)
    target,labels=truths()
    y=target["y"]
    valid=target["mask"][:,None]
    roster=pd.DataFrame(raw["rows"]).assign(rate=2,boundary=lambda v:v.origin)
    table=[]
    for (fold,seed),p in predictions.items():
        for key,point in {**static,**p}.items():
            base=ridge if key=="ridge_detail_signed" else direct
            q=long_rows(roster,seed,"poitiers",key,measures(y,point,valid,base,point-base))
            table.append(q.assign(fold=fold))
    data=pd.concat(table,ignore_index=True)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    q=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    names=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    scores=[]
    for (label,role) in (("all_fits",q),("fixed_42_fold0",q.query('seed==42 and fold==0'))):
        group=files(role,["arm"],names)
        for metric in names:
            m=group[metric].unstack("arm")
            for arm in (*ARMS,"ridge_detail_signed"):
                for benchmark in ("frozen_direct","ordinary_ridge","native","same_coarse","detail_no_signed","detail_permuted"):
                    if arm!=benchmark:
                        scores.append(dict(plan=label,metric=metric,arm=arm,reference=benchmark,
                                           **boot(m[[arm,benchmark]],gain)))
    paired=pd.DataFrame(scores)
    paired.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"FACILITY_PROTOCOL.md"),
         candidate_freeze=lock,lawful=refnote["sha256"],prior_observed_mask=mask_note["masks_sha256"],labels=labels,
         issues=filestamp(packed),issued_before_label_load=True,original_files=roster.file.nunique(),
         new_native_denoises=0,new_confirmation_opened=0,facility_observed_dt=.10,model_rate_equivalent=.036)
    print(paired.query('metric=="mse" and arm in ["detail_signed","ridge_detail_signed"] and reference in ["frozen_direct","ordinary_ridge"]').to_string(index=False))


if __name__=="__main__":
    run()
