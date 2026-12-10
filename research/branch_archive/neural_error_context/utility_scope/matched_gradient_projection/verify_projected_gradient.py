"""Verify gradient-norm matching and reproducibility of the archived fits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_coverage import write
from fit_mixed_piv import OUT as MIXED, STEPS
from fit_phase import trusted
from fit_projected_gradient import HERE,OUT,SEED
from kinematics_data import digest
from score_risk_scale import SCOPES


def run():
    covered=[]
    for j in range(4):
        out=OUT/str(j)
        prev=MIXED/str(SEED)/str(j)
        state=trusted(out,"definition.json")
        d=json.loads((out/"definition.json").read_text())
        assert state["updates"]==1440 and d["schedule"]==digest(prev/"substitutions.csv.gz")
        report=trusted(out/"projected","train.csv")
        log=pd.read_csv(out/"projected"/"train.csv")
        baseline=pd.read_csv(prev/"full"/"one_native"/"train.csv")
        assert log.step.tolist()==list(range(1,1441)) and np.isfinite(log.to_numpy()).all()
        assert report["training_negative_dot_steps"]==int(log.cosine.lt(0).sum())
        assert set(report["products"])=={"train.csv",*[f"step{k}.pt" for k in STEPS]}
        np.testing.assert_allclose(log.grad_norm,log.ordinary_norm,rtol=2e-6,atol=2e-7)
        covered.append(dict(fold=j,steps=len(log),negative_dot_fraction=log.cosine.lt(0).mean(),
                            max_unclipped_gradient_norm_gap=float(log.norm_matching_error.max()),
                            actual_projection_training_seconds=log.seconds.iloc[-1],shared_training_seconds=baseline.seconds.iloc[-1]))
        for scope,folds in SCOPES.items():
            if j in folds:
                p=out/scope
                trusted(p,"physical_leads.csv.gz")
                t=pd.read_csv(p/"physical_leads.csv.gz",usecols=["input_sha256","arm","checkpoint","lead"])
                k=["input_sha256","arm","checkpoint"]
                assert t.groupby(k).lead.nunique().eq(20).all() and not t.duplicated([*k,"lead"]).any()
    work=sorted(HERE.rglob("receipt.json"))
    for p in work:
        d=json.loads(p.read_text())
        assert d["new_native_denoises"]==d["new_confirmation_opened"]==0
        for f,sha in d["products"].items():
            assert digest(p.parent/f)==sha
    for scope in SCOPES:
        assert trusted(HERE/"scores"/scope,"paired.csv")["scope"]==scope
    pd.DataFrame(covered).to_csv(HERE/"optimizer_comparison.csv",index=False)
    write(HERE/"verification.json",dict(seed=SEED,complete_receipts=len(work),optimizer_updates=5760,
                                       trained_checkpoints=12,new_native_denoises=0,new_confirmation_opened=0,
                                       code=digest(Path(__file__)),folds=covered))


if __name__=="__main__":
    run()
