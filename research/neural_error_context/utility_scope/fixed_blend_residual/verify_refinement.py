"""Verify issuance lineage, exact information boundaries and fitted scope artefacts."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_dynamic import setup
from fit_field_refinement import OUT as FIT,STEPS
from fit_phase import trusted
from piv_bridge import SPLITS

from calibration_data import SERIES
from refinement_net import ARMS
from stage_refinement_fields import HERE,OUT as SOURCE,SEEDS,filestamp,trusted_bank


def run():
    obs,observed=trusted_bank("observed")
    issued,issue=trusted_bank("issue")
    predicted,pred=trusted_bank("predictions")
    y,target=trusted_bank("target")
    assert issue["native_steps"]==[99,66,33,0] and issue["new_native_denoises"]==4*len(issued["rows"])
    assert issue["observed"]==filestamp(SOURCE/"observed.json")
    assert pred["issue"]==filestamp(SOURCE/"issue.json")==target["issue"]
    assert target["depends_on_forecast"]==filestamp(SOURCE/"predictions.json")
    assert not observed["future_values_read"] and not issue["future_values_read"] and not pred["future_values_read"]
    assert pred["common_native_trajectories"] and issued["rows"]==y["rows"]==predicted["rows"]
    assert len(issued["rows"])==len(obs["rows"])==60 and issue["new_native_denoises"]==240
    audit=json.loads((SOURCE/"target_disjoint.json").read_text())
    assert audit["admitted_originals"]==15 and len(audit["admitted_rows"])==60
    assert not audit["exact_rejections"] and not audit["local_rejections"]
    receipts=list(HERE.rglob("receipt.json"))
    for r in receipts:
        p=json.loads(r.read_text())
        assert p["new_native_denoises"]==p["new_confirmation_opened"]==0
        for f,sha in p["products"].items():
            assert filestamp(r.parent/f)==sha,(r,f)
    steps,count,valid=0,0,0
    for seed in SEEDS:
        for f in range(4):
            place=FIT/str(seed)/str(f)
            z=json.loads((place/"definition.json").read_text())
            assert z["excluded_reynolds"]==list(SPLITS[f])
            assert z["calibration"]==filestamp(SOURCE/"target_disjoint.json")
            ids=pd.read_csv(place/"train_windows.csv")
            draws=pd.read_csv(place/"step_draws.csv.gz").to_numpy()
            assert len(ids)==z["source_windows"] and not ids.group.isin(SPLITS[f]).any()
            assert draws.shape==(432,8) and draws.min()>=0 and draws.max()<len(ids)
            assert all(len(set(x))==8 for x in ids.file.iloc[draws.ravel()].to_numpy().reshape(draws.shape))
            for arm in ARMS:
                page=place/arm
                q=trusted(page,"train.csv")
                d=pd.read_csv(page/"train.csv")
                assert q["parameters"]==5424 and q["updates"]==STEPS[-1]
                assert len(d)==STEPS[-1] and np.isfinite(d.to_numpy()).all() and (d.step==np.arange(1,433)).all()
                assert d.output_gradient.iloc[0]>0 and d.query_gradient.iloc[1]>0 and d.observed_gradient.iloc[1]>0
                if arm in ("outside","unsigned_outside"):
                    assert d.max_difference_inner_product.max()<2e-8
                assert all(f"step{i}.pt" in q["products"] for i in STEPS)
                steps+=q["updates"]
                count+=1
            scope=SERIES[1] if f==3 else SERIES[0]
            proof=trusted(place/scope,"physical_leads.csv.gz")
            valid+=proof["windows"]
            m=pd.read_csv(place/scope/"physical_leads.csv.gz")
            ids=["input_sha256","checkpoint","arm"]
            assert not m.duplicated([*ids,"lead"]).any() and m.groupby(ids).lead.nunique().eq(20).all()
            assert m.group.isin(SPLITS[f]).all()
            assert trusted(HERE/"matched_ridge"/str(seed)/str(f),"fit.pt")["parameters"]==2016
            trusted(HERE/"ridge_signature"/str(seed)/str(f),"fit_unsigned.pt")
            assert trusted(HERE/"scale_diagnostic"/str(seed)/str(f),"source_group_oof.csv")["nested_source_penalty"]
    assert steps==20736 and count==48 and valid==96*len(SEEDS)
    assert trusted(HERE/"poitiers","paired.csv")["prior_half_parity"]
    for scope in SERIES:
        assert trusted(HERE/"scores"/"repeat"/scope,"paired.csv")["seeds"]==list(SEEDS)
        assert trusted(HERE/"matched_ridge"/"scores"/"repeat"/scope,"paired.csv")["seeds"]==list(SEEDS)
        assert trusted(HERE/"scale_diagnostic"/"scores"/scope,"oracle_scope.csv")["seeds"]==list(SEEDS)
    figures=list((HERE/"figures").glob("*.png"))
    assert len(figures)==10
    for fig in figures:
        with fig.open("rb") as stream:
            a=stream.read(24)
        assert a[:8]==bytes.fromhex("89504e470d0a1a0a") and struct.unpack(">II",a[16:24])==(1500,600)
    write(HERE/"verification.json",dict(code=filestamp(Path(__file__)),train_windows=60,
                 authorized_development_originals=15,native_steps=issue["native_steps"],new_native_denoises=240,
                 new_confirmation_opened=0,receipts_checked=len(receipts),fitted_heads=count,optimizer_updates=steps,
                 learned_neural_checkpoints=count*len(STEPS),main_parameters=5424,validated_lead_figures=len(figures),
                 held_windows_including_seeds=valid,issuance_precedes_target=True,no_test_group_train=True))


if __name__=="__main__":
    setup()
    run()
