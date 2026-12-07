"""Separate legal query-center changes from the center receiving a frozen increment."""

import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_horizon_state import fixed_forecast,open_cache,save_receipt
from fit_joint_modalities import numeric
from fit_measured_scope import with_columns
from fit_medium_transfer import OUT as FIT,ROOT,ROLES,load_fold,numerically_issued,records
from fit_private import load,predict
from frame_reference import rate_id
from initial_inputs import fields,sources
from issue_numeric_seed import bind
from physical_scores import fit_scores
from private_state import features
from regime_data import CENTER,HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

OUT=ROOT/"anchor_diagnostic"
HEAD="recurrent_seed"


@torch.inference_mode()
def run():
    panels,groups,extra,info=sources()
    m=(panels,groups,extra,fields((*panels.values(),extra)),open_cache())
    p,x,q,f,evidence=numeric()
    n=(p,x,q,f,numerically_issued())
    status=FIT/"42"
    receipt=read_json(status/"receipt.json")
    rows=[]
    for fold,withdraw in enumerate(FOLDS):
        _,_,targets=load_fold(fold,withdraw,m,n)
        heads={}
        for role in ROLES:
            name=f"{role}/{fold}/{HEAD}"
            path=status/name
            assert sha_file(path/"receipt.json")==receipt["fits"][name]
            heads[role]=load(path,960)
        for target in targets:
            center=target.references[CENTER].cuda()
            issued=target.base()
            alternate=torch.cat((issued[:,:,:1],center[:,:,1:]),dim=2)
            base={"strong":issued.cpu(),"release":alternate.cpu()}
            spec=target.data
            present=spec["x"]
            h,b=(spec["refs"][k] for k in (HISTORY,"native"))
            ve=bind(present,h,b,center,None,spec["rows"],spec["features"][:2])
            other=features(ve,present,target.initial,center,rate_id(ve,center))
            cues={"strong":target.features(),"release":other}
            for name,reference in base.items():
                records(rows,target,fold,"base_"+name,0,42,reference)
            for role,head in heads.items():
                for query,features0 in cues.items():
                    delta,_=predict(head,features0,HEAD)
                    for addition,base0 in base.items():
                        point=base0+delta
                        assert torch.equal(point[:,:,:1],issued[:,:,:1].cpu())
                        records(rows,target,fold,f"{role}_{query}_to_{addition}",960,42,point)
    raw=with_columns(pd.DataFrame(rows))
    keys=["scope","file","boundary","rate","arm","checkpoint"]
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    comparisons=[(f"{token}_{q}_to_{base}",f"base_{base}") for token in ROLES
                 for q in ("strong","release") for base in ("strong","release")]
    OUT.mkdir(exist_ok=True)
    fit_scores(raw,comparisons,(960,)).to_csv(OUT/"paired.csv",index=False)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"ANCHOR_PROTOCOL.md"),
                 fit=sha_file(status/"receipt.json"),observed=dict(measured=info,numerical=evidence),
                 inference_selection=False,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
