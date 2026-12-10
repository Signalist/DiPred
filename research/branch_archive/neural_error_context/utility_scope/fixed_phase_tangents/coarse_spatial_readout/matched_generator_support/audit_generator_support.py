"""Audit real outer replay, field identity and the train-to-held alignment difference."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from generator_corrector import ANCHORS, ARMS
from innovation_assay import long_rows, measures
from issue_generator_support import conditions, read
from run_generator_support import CACHE, HERE, OOF, OUT
from stage_refinement_fields import filestamp
from strong_measured import measured, packet


AUDIT=HERE/"audit"


def audit_products():
    counters={}
    for f in sorted(OUT.rglob("receipt.json")):
        proof=json.loads(f.read_text())
        for name in proof.get("products",{}):
            assert (f.parent/name).is_file()
            trusted(f.parent,name)
            suffix=(Path(name).suffix or "plain")
            counters[suffix]=counters.get(suffix,0)+1
    assert counters[".pt"]==144
    return counters


def raw_inputs(p):
    return dict(observed=p.obs,native=p.native,history=p.history,strong=p.anchor,
                rate=torch.as_tensor(p.meta.rate.to_numpy()),dt=torch.as_tensor(p.meta.dt.to_numpy(),dtype=p.obs.dtype))


def run():
    setup()
    torch.set_num_threads(4)
    rights=trusted(OOF,"nested_groups.csv")
    receipt=trusted(OUT,"leads.csv.gz")
    for suffix,digest in receipt["code"].items():
        assert filestamp(HERE/suffix)==digest
    base=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    path=base/rights["pack"]
    assert rights["pack_sha256"]==receipt["issue_proof"]==filestamp(path) and rights["no_stored_future_targets"]
    bundle=torch.load(path,map_location="cpu",weights_only=True)
    ds=measured()
    rows=[]; time=[]; checked=[]
    for j, fold in enumerate(bundle["folds"]):
        folder=OUT/str(j)
        own=trusted(folder,"leads.csv.gz")
        stored_issue=CACHE/own["auxiliary_issue"]
        assert filestamp(stored_issue)==own["auxiliary_sha256"]
        saved=torch.load(stored_issue,map_location="cpu",weights_only=True)
        assert set(saved)=={"fitting","held"}
        real=packet(fold["outer"],fold["outer_issue"],ds[fold["scope"]])
        fields=raw_inputs(real)
        aux=folder/"auxiliaries"/"outer"
        try:
            conditions(aux,{**fields,"future":torch.empty(0)},"cuda")
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected fields accepted")
        start=perf_counter()
        space,ref=conditions(aux,fields,"cuda")
        for a in ("latest","mean"):
            torch.testing.assert_close(ref[a].cpu(),saved["held"][a][0],atol=0,rtol=0)
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        timing=[]
        valid=torch.ones_like(real.target[:,:1])
        for reference in ANCHORS:
            anchor=ref[reference].cpu()
            for arm in ARMS:
                w=folder/reference/arm/"step384.pt"
                start=perf_counter()
                pred=read(w,arm,reference,space,ref,"cuda")
                torch.cuda.synchronize()
                timing.append(perf_counter()-start)
                summary=measures(real.target,pred,valid,anchor,pred-anchor)
                rows.append(long_rows(real.meta,42,fold["scope"],arm,summary).assign(reference=reference,fold=j))
        time.append(dict(fold=j,windows=len(real.obs),legal_features_seconds=elapsed,head_median_seconds=float(np.median(timing))))
        checked.append(dict(fold=j,originals=real.meta.file.nunique(),windows=len(real.obs),separated_auxiliaries=True))
    total=pd.concat(rows,ignore_index=True)
    comparison=pd.read_csv(OUT/"leads.csv.gz",low_memory=False)
    stored=comparison.query('arm in @ARMS and role=="held" and checkpoint==384')
    keys=["file","origin","boundary","rate","scope","arm","lead","reference","fold"]
    agree=total.merge(stored,on=keys,suffixes=("_issue","_archived"),validate="one_to_one")
    assert len(agree)==len(total)==len(stored)
    np.testing.assert_allclose(agree.mse_issue,agree.mse_archived,atol=1e-9,rtol=4e-6)
    AUDIT.mkdir(exist_ok=True)
    compare=comparison.query('checkpoint==384').copy()
    columns=["mse","base","alignment","energy","utility","dynamic","lag1","lag4"]
    means=compare.groupby(["role","scope","fold","reference","arm","file"],as_index=False)[columns].mean()
    means.to_csv(AUDIT/"per_original.csv",index=False)
    filewise=means.groupby(["role","scope","fold","reference","arm"],as_index=False)[columns].mean()
    filewise.to_csv(AUDIT/"alignment.csv",index=False)
    pd.DataFrame(time).to_csv(AUDIT/"replay_timing.csv",index=False)
    counts=audit_products()
    save(AUDIT,inference_code=filestamp(HERE/"issue_generator_support.py"),code=filestamp(__file__),products_by_type=counts,
         data=receipt["issue_proof"],roles=checked,valid_replayed_leads=len(agree),
         max_mse_delta=float((agree.mse_issue-agree.mse_archived).abs().max()),
         new_native_denoises=0,new_confirmation_opened=0)
    print("Verified",len(agree),"real held lead rows; max parity",float((agree.mse_issue-agree.mse_archived).abs().max()))


if __name__=="__main__":
    run()
