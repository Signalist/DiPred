"""Validate preserved schedule identity, training budget and exported products."""

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_risk_scale import HERE,MIXED,OUT,SEED,STEPS
from fit_phase import trusted
from kinematics_data import digest
from score_risk_scale import SCOPES

def verify():
    all_paths=sorted(HERE.rglob("receipt.json"))
    for p in all_paths:
        r=json.loads(p.read_text())
        assert r.get("new_native_denoises",0)==r.get("new_confirmation_opened",0)==0
        for file,checksum in r["products"].items():
            assert digest(p.parent/file)==checksum
    windows,pics=0,0
    denominators={}
    for j in range(4):
        folder=OUT/str(j)
        prior=MIXED/str(SEED)/str(j)
        s=json.loads((folder/"definition.json").read_text())
        a=json.loads((prior/"definition.json").read_text())
        assert s["prior_run"]==digest(prior/"receipt.json")
        assert s["prior_measured_norm"]==a["norms"]["measured"]
        assert s["common_measured_norm"]==a["norms"]["numeric"]["numerical_controlled_cylinder"]
        assert s["source"]==a["source"]
        log=trusted(folder/"common","train.csv")
        assert log["steps"]==1440 and log["parameters"]==19616
        trace=pd.read_csv(folder/"common"/"train.csv")
        assert np.isfinite(trace.to_numpy()).all() and trace.step.tolist()==list(range(1,1441))
        assert min(trace.loc[1,["query_gradient","state_gradient","initial_gradient"]])>0
        denominators[str(j)]=s["training_sample_weight_ratio"]
        for scope,folds in SCOPES.items():
            if j in folds:
                windows+=trusted(folder/scope,"physical_leads.csv.gz")["windows"]
    for path in (HERE/"scores").rglob("*.png"):
        with path.open("rb") as f:
            h=f.read(24)
        assert h[:8]==bytes.fromhex("89504e470d0a1a0a")
        assert struct.unpack(">II",h[16:24])==(1500,600)
        pics+=1
    assert pics==4
    write(HERE/"verification.json",dict(seed=SEED,folds=4,parameter_count=19616,updates=5760,trained_checkpoints=12,
          new_native_denoises=0,new_confirmation_opened=0,matched_original_timed_windows=windows,
          figure_count=pics,checkpoints_steps=STEPS,matched_scale_recipes=denominators,
          scoped_receipts=len(all_paths),code=digest(Path(__file__))))


if __name__=="__main__":
    verify()
