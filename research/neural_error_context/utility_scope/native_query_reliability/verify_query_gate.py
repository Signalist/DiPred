"""Validate real fit products and the frozen diagnostics before publishing."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_mixed_piv import OUT as MIXED,STEPS
from fit_phase import trusted
from fit_query_gate import HERE,OUT
from kinematics_data import digest
from query_gate import ARMS
from score_mixed_piv import SCOPES,scope_folds


def verify():
    receipts=list(HERE.rglob("receipt.json"))
    for p in receipts:
        o=json.loads(p.read_text())
        assert o.get("new_native_denoises",0)==o.get("new_confirmation_opened",0)==0
        for f,sha in o["products"].items():
            assert digest(p.parent/f)==sha,(p,f)
    fits,windows,steps=0,0,0
    costs=[]
    for fold in (*range(4),"deployment"):
        root=OUT/"42"/str(fold)
        previous=MIXED/"42"/str(fold)
        check=trusted(root,"definition.json")
        spec=json.loads((root/"definition.json").read_text())
        assert spec["parent"]==digest(previous/"receipt.json") and spec["schedule"]==digest(previous/"substitutions.csv.gz")
        assert check["energy_and_endpoint_checks"] and check["updates"]==1440*len(ARMS)
        prev=trusted(previous/"full"/"one_native","train.csv")
        old=pd.read_csv(previous/"full"/"one_native"/"train.csv")
        costs.append(dict(fold=fold,method="old_shared_mixed",parameters=prev["parameters"],elapsed=old.seconds.iloc[-1]))
        for arm in ARMS:
            p=root/arm
            r=trusted(p,"train.csv")
            want={"half_query":19616,"scalar_query":19622}.get(arm,19761)
            assert r["parameters"]==want and r["updates"]==1440
            log=pd.read_csv(p/"train.csv")
            assert np.isfinite(log.to_numpy()).all() and log.step.tolist()==list(range(1,1441))
            assert log.loc[0,"decoder_gradient"]>0 and log.loc[0,"gate_mean"]==.5
            if arm!="half_query":
                assert log.loc[1,"router_gradient"]>0
            assert all(f"step{k}.pt" in r["products"] for k in STEPS)
            costs.append(dict(fold=fold,method=arm,parameters=want,elapsed=log.seconds.iloc[-1]))
            fits+=1
            steps+=r["updates"]
        for scope in SCOPES:
            if fold not in scope_folds(scope):
                continue
            p=root/scope
            m=trusted(p,"physical_leads.csv.gz")
            windows+=m["windows"]
            x=pd.read_csv(p/"physical_leads.csv.gz",usecols=["input_sha256","checkpoint","arm","lead"])
            keys=["input_sha256","checkpoint","arm"]
            assert not x.duplicated([*keys,"lead"]).any() and x.groupby(keys).lead.nunique().eq(20).all()
            gate=pd.read_csv(p/"routes.csv.gz",usecols=["input_sha256","arm","step","lead","native_query_weight"])
            assert gate.native_query_weight.between(0,1).all()
            assert not gate.duplicated(["input_sha256","arm","step","lead"]).any()
    assert fits==25 and windows==1850 and steps==36000
    for scope in SCOPES:
        s=trusted(HERE/"scores"/"pilot"/scope,"paired.csv")
        assert s["seeds"]==[42] and s["scope"]==scope
    trusted(HERE/"endpoint_opportunity","physical_risk.csv")
    trusted(HERE/"frozen_query_response","physical_risk.csv")
    assert trusted(HERE/"specialist_envelope","paired_physical.csv")["offline_oracle_only"]
    assert trusted(HERE/"specialist_poitiers","physical_leads.csv.gz")["specialist_and_additive_20_lead_parity"]
    smoke=json.loads((HERE/"inference_cache.json").read_text())
    assert smoke["first_ten_invariant"] and smoke["batch_reorder"] and len(smoke["arms"])==len(ARMS)
    assert trusted(HERE/"specialist_envelope","specialist_roster.csv")["shared_native_physical_bytes"]
    preflight=trusted(HERE/"refinement_support_metadata","roster.json")
    assert preflight["no_new_velocity_bytes_read"] and preflight["final_heads_unused_originals"]==15
    live=json.loads((HERE/"shared_live_audit.json").read_text())
    assert live["new_native_denoises"]==8 and live["new_confirmation_opened"]==0
    assert live["observed_only"] and live["unchanged_single_native"] and not live["used_future"]
    assert [z["rate"] for z in live["windows"]]==[1,2]
    assert all(z["native_denoises"]==4 and z["native_steps"]==[99,66,33,0] for z in live["windows"])
    images=list((HERE/"figures"/"pilot").glob("*.png"))
    other=list((HERE/"figures"/"fixed_half").glob("*.png"))
    assert len(images)==12 and len(other)==10
    images+=other
    for item in images:
        with item.open("rb") as f:
            signature=f.read(24)
        assert signature[:8]==bytes.fromhex("89504e470d0a1a0a") and struct.unpack(">II",signature[16:24])==(1500,600)
    pd.DataFrame(costs).to_csv(HERE/"actual_training_cost.csv",index=False)
    write(HERE/"verification.json",dict(code=digest(Path(__file__)),complete_receipts=len(receipts),
          fits=fits,trainable_weight_files=fits*len(STEPS),updates=steps,held_windows=windows,
          new_native_denoises=0,shared_online_audit_denoises=8,new_confirmation_opened=0,paired_with_provenance=True,
          figure_count=len(images),energy_check_on_real_cases=True))


if __name__=="__main__":
    verify()
