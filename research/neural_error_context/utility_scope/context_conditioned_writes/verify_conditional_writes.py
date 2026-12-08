"""Verify same-capacity fitted products and scope coverage."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from conditional_head import ARMS
from fit_conditional_writes import HERE, MIXED, OUT, STEPS
from fit_phase import trusted
from kinematics_data import digest
from score_mixed_piv import SCOPES, scope_folds


def run():
    receipts=list(HERE.rglob("receipt.json"))
    for p in receipts:
        data=json.loads(p.read_text())
        assert data.get("new_native_denoises",0)==data.get("new_confirmation_opened",0)==0
        for f,sha in data["products"].items():
            assert digest(p.parent/f)==sha,(p,f)
    windows,updates,histories=0,0,[]
    for seed in (42,7,109):
        for fold in (0,1,2,3,"deployment"):
            base=OUT/str(seed)/str(fold)
            old=MIXED/str(seed)/str(fold)
            assert trusted(base,"definition.json")["matched_training_recipe"]
            r=json.loads((base/"definition.json").read_text())
            assert r["schedule"]==digest(old/"substitutions.csv.gz")
            read=json.loads((old/"definition.json").read_text())
            assert read["norms"]==r["prior_risk"] and read["measured"]==r["measured"] and read["source"]==r["source"]
            required=tuple(ARMS) if seed==42 else ("local_additive","local_product")
            assert set(r["arms"])==set(required)
            for arm in required:
                path=base/arm
                receipt=trusted(path,"train.csv")
                assert receipt["initial_matches_original"] and receipt["updates"]==1440 and receipt["parameters"]==19616
                trace=pd.read_csv(path/"train.csv")
                assert trace.step.tolist()==list(range(1,1441)) and np.isfinite(trace.to_numpy()).all()
                assert trace.decoder_gradient.iloc[0]>0
                assert (trace.loc[1,["initial_gradient","query_gradient","state_gradient"]]>0).all()
                for t in STEPS:
                    assert (path/f"step{t}.pt").exists()
                histories.append(dict(arm=arm,seed=seed,fold=fold,seconds=trace.seconds.iloc[-1]))
                updates+=1440
            for scope in SCOPES:
                if fold in scope_folds(scope):
                    path=base/scope
                    windows+=trusted(path,"physical_leads.csv.gz")["windows"]
                    table=pd.read_csv(path/"physical_leads.csv.gz",usecols=["input_sha256","checkpoint","arm","lead"])
                    key=["input_sha256","checkpoint","arm"]
                    assert table.groupby(key).lead.nunique().eq(20).all()
                    assert not table.duplicated([*key,"lead"]).any()
    figs=list((HERE/"figures").glob("*.png"))
    assert len(figs)==12
    for f in figs:
        with f.open("rb") as image:
            h=image.read(24)
        assert h[:8]==bytes.fromhex("89504e470d0a1a0a") and struct.unpack(">II",h[16:24])==(1500,600)
    auxiliary={}
    for category,variants in (("support_controls",("unsigned","observed_motion")),
                              ("history_query",("matched_history_query",))):
        auxiliary[category]=0
        for j in range(4):
            p=HERE/category/str(j)
            auxiliary[category]+=trusted(p,"definition.json")["updates"]
            for method in variants:
                state=trusted(p/method,"train.csv")
                assert state["updates"]==1440 and state["parameters"]==19616
                assert all(f"step{k}.pt" in state["products"] for k in STEPS)
    for scope in SCOPES:
        assert trusted(HERE/"scores"/"repeat"/scope,"paired.csv")["seeds"]==[42,7,109]
    assert trusted(HERE/"poitiers","paired.csv")["originals"]==5
    assert all(trusted(HERE/"support_scores"/x,"paired.csv")["seed"]==42 for x in ("source_released","measured_original","measured_expanded"))
    assert all(trusted(HERE/"history_query_scores"/x,"paired.csv")["seed"]==42 for x in ("source_released","measured_original","measured_expanded"))
    write(HERE/"verification.json",dict(code=digest(Path(__file__)),receipts_checked=len(receipts),
          optimizer_updates=updates,scored_windows_including_repeats=windows,model_count=len(histories),
          trained_checkpoint_count=len(histories)*len(STEPS),trainable_parameters=19616,
          no_new_confirmation=True,new_native_denoises=0,figures=len(figs),auxiliary_optimizer_updates=auxiliary))
    pd.DataFrame(histories).to_csv(HERE/"training_time.csv",index=False)


if __name__=="__main__":
    run()
