"""Quantify continuity across seeds on the same held real originals."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_boundary_oscillator import ANCHOR_LABEL,ARMS,FIXED,OUT,ROOT,STEPS
from fit_dynamic_oscillator import EMPIRICAL,OUT as DYNAMIC
from fit_horizon_state import save_receipt,verify
from physical_scores import fit_scores
from replicate_dynamic import SEEDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_dictionary import NAMES,curves
from score_direction_panel import OUT as PREVIOUS
from score_supervised import later_only

DEST=ROOT/"boundary_replication"


def run():
    seeds=[]
    for s in SEEDS:
        trained,basic=OUT/str(s),DYNAMIC/str(s)
        receipts=verify(trained),verify(basic)
        assert receipts[0]["updates"]==5760 and receipts[1]["updates"]==7200
        a=checked(trained,"physical_leads.csv.gz")
        b=checked(basic,"physical_leads.csv.gz")
        anchor_parity(a,b,ANCHOR_LABEL,ANCHOR_LABEL)
        anchor_parity(a,b,EMPIRICAL,EMPIRICAL)
        seeds.append(pd.concat((a,b[b.arm.eq("oscillator")]),ignore_index=True))
    keys=["scope","fold","file","origin","rate","lead","checkpoint","arm"]
    values=pd.concat(seeds,ignore_index=True)
    assert not values.duplicated([*keys,"seed"]).any()
    assert values.groupby(keys).seed.nunique().eq(3).all()
    comparisons=[(arm,ANCHOR_LABEL) for arm in (*ARMS,FIXED,EMPIRICAL,"oscillator")]
    comparisons.extend(("anchored",reference) for reference in (*ARMS[1:],FIXED,EMPIRICAL,"oscillator"))
    pooled=pd.concat((fit_scores(values,comparisons,STEPS),later_only(values,comparisons)),ignore_index=True)
    by_seed=pd.concat((fit_scores(v,comparisons,STEPS).assign(seed=s) for v,s in zip(seeds,SEEDS)),ignore_index=True)
    DEST.mkdir(exist_ok=True)
    pooled.to_csv(DEST/"pooled.csv",index=False)
    by_seed.to_csv(DEST/"by_seed.csv",index=False)
    previous=checked(PREVIOUS,"physical_leads.csv.gz")
    plotted=pd.concat((values,previous[previous.arm.isin(("native","simple_refit"))]),ignore_index=True)
    NAMES.update(anchored="Observation-anchored",anchored_fixed="Fixed anchored oscillator",offset="Trainable offset envelope",
                 oscillator="Oscillator without endpoint constraint",fixed_dynamic="Fixed oscillator")
    curves(plotted,DEST,480,{ANCHOR_LABEL,"native","simple_refit","anchored",FIXED,"oscillator","offset"})
    save_receipt(DEST,"receipt.json",code=sha_file(Path(__file__)),seeds=list(SEEDS),
                 boundary={str(s):sha_file(OUT/str(s)/"receipt.json") for s in SEEDS},
                 dynamic={str(s):sha_file(DYNAMIC/str(s)/"receipt.json") for s in SEEDS},
                 original_windows=64,original_files=16,new_native_denoises=0,confirmation_opened=0)
    print(pooled.query("view=='full' and rate==0 and checkpoint==480 and arm=='anchored' and "
                       "(reference==@ANCHOR_LABEL or metric in ['mse','first','late5'])")
          [["reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
