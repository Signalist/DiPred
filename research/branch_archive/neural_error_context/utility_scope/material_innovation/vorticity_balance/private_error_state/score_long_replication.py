"""Score the three long-budget seeds with matched direct and source references."""

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from budget_private import OUT as BUDGET, STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from replicate_long import ROOT, MODES, PAIRS
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw
from score_private import common_times,compare_prior

NAMES={"native":"Native DiPred","simple_refit":"SimpleRes","joint_by_rate_lead":"Joint source fit",
       "parallel_seed":"Parallel private state","recurrent_seed":"Recurrent private state",
       "immediate_query":"Per-frame direct encoder"}


def run():
    paths={42:BUDGET,7:ROOT/"7",109:ROOT/"109"}
    out=ROOT/"score"
    out.mkdir(exist_ok=True)
    reference=compare_prior()
    pairs=[*PAIRS,*((a,b) for a in MODES for b in ("native","simple_refit","ordinary_ridge","source_oof_simplex"))]
    frames=[]
    ss=[]
    for seed,path in paths.items():
        q=checked(path,"physical_leads.csv.gz").query("arm in @MODES")
        assert q.seed.eq(seed).all()
        frames.append(q)
        ss.append(fit_scores(pd.concat((q,reference),ignore_index=True),pairs,STEPS).assign(seed=seed))
    raw=pd.concat((*frames,reference),ignore_index=True)
    keys=["scope","file","boundary","rate","seed","arm","checkpoint"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    main=fit_scores(raw,pairs,STEPS)
    main.to_csv(out/"paired.csv",index=False)
    pd.concat(ss,ignore_index=True).to_csv(out/"seed_paired.csv",index=False)
    current=raw[raw.checkpoint.isin((0,960))]
    current_for_bands=current.assign(checkpoint=480)
    interval_raw(current_for_bands,pairs).to_csv(out/"interval_paired.csv",index=False)
    common_times(current_for_bands,pairs).to_csv(out/"common_time_paired.csv",index=False)
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    curves=[]
    for (scope,rate),p in current[current.arm.isin(NAMES)].groupby(["scope","rate"]):
        a=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert a.index.tolist()==list(range(1,21))
        render(a,NAMES,out/f"{scope}_{rate}")
        curves.append(a.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    assert len(list(out.glob("*.png")))==8 and all(Image.open(p).size==(1500,600) for p in out.glob("*.png"))
    save_receipt(out,"receipt.json",code=sha_file(__file__),fits={str(s):sha_file(a/"receipt.json") for s,a in paths.items()},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
