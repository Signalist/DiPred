"""Audit fold-held issue parity and isolate fit, transfer and output-span limitations."""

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
from local_corrector import pool, expand
from directional_probe import ARMS, HERE, OOF, OUT, joined, measured, packet
from replay_probe import load, predict
from stage_refinement_fields import filestamp


REPORT = HERE / "diagnosis"


def inputs(p):
    return dict(observed=p.obs,native=p.native,history=p.history,anchor=p.anchor,
                rate=torch.as_tensor(p.meta.rate.to_numpy()))


@torch.inference_mode()
def oracle(p):
    a, e = p.anchor, p.target-p.anchor
    direction = pool(p.native-a)
    active = direction.square().sum(1,keepdim=True).gt(1e-14)
    u = direction/direction.square().sum(1,keepdim=True).sqrt().clamp_min(1e-7)
    v = torch.stack((-u[:,1],u[:,0]),dim=1)
    z = pool(e)
    parallel = u*(z*u).sum(1,keepdim=True)*active
    transverse = v*(z*v).sum(1,keepdim=True)*active
    assert float((parallel*transverse).sum(1).abs().max()) < 1e-8
    return {"offline_oracle_parallel":a+expand(parallel),
            "offline_oracle_across":a+expand(transverse),
            "offline_oracle_joint":a+expand(parallel+transverse)}


def rows(p, pred, fold, role, panel):
    mask=torch.ones_like(p.target[:,:1])
    table=[long_rows(p.meta,42,panel,arm,measures(p.target,y,mask,p.anchor,y-p.anchor)).assign(fold=fold,role=role)
           for arm,y in pred.items()]
    return pd.concat(table,ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    proof=trusted(OOF,"nested_groups.csv")
    run_proof=trusted(OUT,"leads.csv.gz")
    assert run_proof["code"]==filestamp(HERE/"directional_probe.py") and run_proof["protocol"]==filestamp(HERE/"PROTOCOL.md")
    verified=0
    for f in sorted(OUT.rglob("receipt.json")):
        for name in json.loads(f.read_text()).get("products",{}):
            trusted(f.parent,name)
            verified+=1
    data_cache=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    path=data_cache/proof["pack"]
    assert proof["no_stored_future_targets"] and filestamp(path)==run_proof["data"]==proof["pack_sha256"]
    contents=torch.load(path,map_location="cpu",weights_only=True)
    datasets=measured()
    all_cases=joined(datasets)
    helper=Support()
    stages=[]
    for j, fold in enumerate(contents["folds"]):
        for role, real in (("fitting",packet(fold["source"],fold["source_issue"],all_cases)),
                           ("held",packet(fold["outer"],fold["outer_issue"],datasets[fold["scope"]]))):
            x=inputs(real)
            preds={arm:predict(load(OUT/str(j)/arm/"step384.pt"),arm,x,helper) for arm in ARMS}
            try:
                predict(load(OUT/str(j)/ARMS[0]/"step384.pt"),ARMS[0],{**x,"future":torch.empty(0)},helper)
            except ValueError:
                pass
            else:
                raise AssertionError("Unexpected future tensor accepted")
            stages.append(rows(real,{"frozen_direct":real.anchor,**preds,**oracle(real)},j,role,fold["scope"]))
    res=pd.concat(stages,ignore_index=True)
    baseline=pd.read_csv(OUT/"leads.csv.gz",low_memory=False)
    old=baseline.query('checkpoint==384 and arm in @ARMS')
    fresh=res.query('role=="held" and arm in @ARMS')
    ids=["file","origin","boundary","rate","scope","arm","lead"]
    paired=old.merge(fresh,on=ids,suffixes=("_old","_replay"),validate="one_to_one")
    assert len(paired)==len(old)==len(fresh)
    np.testing.assert_allclose(paired.mse_old,paired.mse_replay,atol=1e-9,rtol=4e-6)
    REPORT.mkdir(exist_ok=True)
    res.to_csv(REPORT/"physical_leads.csv.gz",index=False,compression=GZIP)
    grouping=["scope","fold","role","arm","file"]
    values=["mse","dynamic","lag1","lag4","alignment","energy"]
    files=res.groupby(grouping)[values].mean().reset_index()
    file_risk=files.groupby(grouping[:-1])[values].mean().reset_index()
    base=file_risk.query('arm=="frozen_direct"')[["scope","fold","role","mse"]].rename(columns={"mse":"frozen_mse"})
    report=file_risk.merge(base,on=["scope","fold","role"],validate="many_to_one")
    report["gain_pct"]=100*(1-report.mse/report.frozen_mse)
    report.to_csv(REPORT/"summary.csv",index=False)
    save(REPORT,code=filestamp(__file__),inference_code=filestamp(HERE/"replay_probe.py"),
         data=run_proof["data"],checkpoints=len(list(OUT.glob("*/*/step*.pt"))),
         verified_products=verified,replayed_leads=len(paired),max_parity_diff=float((paired.mse_old-paired.mse_replay).abs().max()),
         new_native_denoises=0,new_confirmation_opened=0)
    print(report.query('arm in ["offline_oracle_joint","signed_orientation","support_energy"]')
          [["scope","fold","role","arm","gain_pct"]].to_string(index=False))


if __name__=="__main__":
    run()
