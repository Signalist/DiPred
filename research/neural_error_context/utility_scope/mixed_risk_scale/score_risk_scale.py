"""Score changed risk scaling against the exact same archived cases and heads."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fit_risk_scale import HERE, MIXED, OUT as FIT, SEED, STEPS
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_blend import KEYS, METRICS, read
from score_mixed_piv import group_intervals
from score_split_state import book, comparisons

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

OUT=HERE/"scores"
SCOPES={"source_released":(0,1,2,3),"measured_original":(0,1,2),"measured_expanded":(3,)}
SAME={"domain_risk":"full_one_native","numeric_only":"numeric_one_native","frozen_split":"frozen_split"}
LABELS={"native":"Native DiPred","numeric_only":"Numeric-only state","domain_risk":"Per-domain scale",
        "physical_common":"Common physical scale"}


def compare(scope,folds):
    frames,natives,provenance=[],[],{}
    keys=["input_sha256","file","checkpoint","lead","arm"]
    for fold in folds:
        own=FIT/str(fold)/scope
        frozen=MIXED/str(SEED)/str(fold)/scope
        current=read(own,"physical_leads.csv.gz")
        old=read(frozen,"physical_leads.csv.gz")
        baseline=current[current.arm.isin(SAME)].assign(arm=lambda q:q.arm.map(SAME))
        old_baseline=old[old.arm.isin(SAME.values())]
        q=baseline.merge(old_baseline,on=keys,validate="one_to_one",suffixes=("","_old"))
        assert len(q)==len(baseline)==len(old_baseline)
        np.testing.assert_allclose(q.mse,q.mse_old,rtol=5e-7,atol=1e-9)
        frames.append(current)
        natives.append(old[old.arm.eq("native")])
        provenance[str(fold)]=dict(current_score=digest(own/"receipt.json"),matched=digest(frozen/"receipt.json"))
    raw=pd.concat(frames,ignore_index=True)
    by=book(raw,(SEED,))
    prior=pd.DataFrame(columns=KEYS)
    delta=comparisons(by,prior,checks={"physical_common":tuple(SAME),"domain_risk":("numeric_only","frozen_split")})
    path=OUT/scope
    path.mkdir(exist_ok=True,parents=True)
    if scope.startswith("measured"):
        delta=group_intervals(delta,by,prior,raw)
        old_native=pd.concat(natives,ignore_index=True)
        assert old_native.input_sha256.nunique()==raw.input_sha256.nunique()
        both=pd.concat((raw,old_native),ignore_index=True).query("checkpoint==1440")
        both=both[both.arm.isin(LABELS)]
        first=both.groupby(["arm","file","rate","lead"]).mse.mean()
        risk=first.groupby(level=["arm","file","lead"]).mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert set(risk.columns)==set(LABELS)
        render(risk,LABELS,path/"full")
        risk.to_csv(path/"curves.csv")
    by.to_csv(path/"files.csv.gz",index=False,compression=GZIP)
    by.groupby([*KEYS[:5],"seed"])[METRICS].mean().reset_index().to_csv(path/"absolute.csv",index=False)
    delta.to_csv(path/"paired.csv",index=False)
    save(path,scope=scope,seed=SEED,code=digest(Path(__file__)),score_provenance=provenance,
         new_native_denoises=0,new_confirmation_opened=0,reference_lead_scores_reproduced=True)
    show=delta.query('checkpoint==1440 & rate=="pooled" & seed=="mean_seed" & metric=="mse"')
    print(scope,flush=True)
    print(show[["domain","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    for name,folds in SCOPES.items():
        compare(name,folds)
