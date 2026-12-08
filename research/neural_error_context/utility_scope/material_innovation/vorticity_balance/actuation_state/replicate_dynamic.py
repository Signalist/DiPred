"""Pool only matching seeds, originals and windows in the oscillator replication."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_dynamic_oscillator import ANCHOR_LABEL,ARMS,EMPIRICAL,OUT,ROOT,STEPS
from fit_horizon_state import save_receipt,verify
from physical_scores import fit_scores
from score_actual_transfer import anchor_parity
from score_components import checked
from score_supervised import later_only

SEEDS=(42,7,109)


def run():
    a=[]
    for seed in SEEDS:
        work=OUT/str(seed)
        fit=verify(work)
        assert len(fit["products_by_fit"])==15 and fit["updates"]==7200
        frame=checked(work,"physical_leads.csv.gz")
        assert set(frame.seed)=={seed}
        if a:
            for ref in (ANCHOR_LABEL,EMPIRICAL):
                anchor_parity(a[0],frame,ref,ref)
        a.append(frame)
    fields=["scope","fold","file","origin","rate","lead","checkpoint","arm"]
    values=pd.concat(a,ignore_index=True)
    assert not values.duplicated([*fields,"seed"]).any()
    assert values.groupby(fields).seed.nunique().eq(len(SEEDS)).all()
    pairs=[(k,ANCHOR_LABEL) for k in (*ARMS,EMPIRICAL)]
    pairs.extend(("oscillator",a) for a in (*ARMS[1:],EMPIRICAL))
    out=ROOT/"dynamic_replication"
    out.mkdir(exist_ok=True)
    each=pd.concat((fit_scores(frame,pairs,STEPS).assign(seed=s) for s,frame in zip(SEEDS,a)),ignore_index=True)
    pooled=pd.concat((fit_scores(values,pairs,STEPS),later_only(values,pairs)),ignore_index=True)
    each.to_csv(out/"by_seed.csv",index=False)
    pooled.to_csv(out/"pooled.csv",index=False)
    report=pooled.query("scope=='measured_original' and view=='full' and rate==0 and checkpoint==480")
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),
                 fits={str(s):sha_file(OUT/str(s)/"receipt.json") for s in SEEDS},
                 original_windows=64,original_files=16,new_native_denoises=0,confirmation_opened=0)
    print(report.query("arm=='oscillator' and (reference==@ANCHOR_LABEL or metric=='mse')")
          [["arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
