"""Keep individual-seed comparisons and matched in-medium hidden-stage effects."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from fit_band_state import STEPS
from fit_hidden_controls import VARIANTS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_hidden import archives
from score_hidden_followups import settle

ROOT=Path(__file__).resolve().parent
SEEDS=(42,7,109)
PAIR="hidden_aligned"
KEYS=("strong_fixed","seed_only","native","simple_refit","measured_recurrent_seed","mixed_recurrent_seed",
      "joint_ref_measured","mixed_high_history","complement_native","published_combination","ordinary_ridge",
      "empirical_replayed","hidden_parallel","clean_fields","hidden_mismatch","hidden_erased")


def individual():
    old,reference=archives()
    old=old[old.arm.isin(KEYS)]
    source=[ROOT/f"fits/measured_{s}" for s in SEEDS]
    values=[]
    for seed,path in zip(SEEDS,source):
        proposed=checked(path,"physical_leads.csv.gz")
        assert proposed.seed.eq(seed).all()
        aggregate=["mixed_high_history","complement_native"]
        repeat=old.arm.isin(aggregate)
        base=old[repeat | old.seed.isin((0,42,seed))].copy()
        paired=base.arm.isin(("measured_recurrent_seed","mixed_recurrent_seed"))
        base=base[~paired | base.seed.eq(seed)]
        clean=pd.concat((proposed,base),ignore_index=True)
        values.append(fit_scores(clean,[(PAIR,r) for r in KEYS],STEPS).assign(seed=seed))
    out=ROOT/"score/measured_seed_details"
    out.mkdir(exist_ok=True)
    pd.concat(values,ignore_index=True).to_csv(out/"seed_paired.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),seeds=list(SEEDS),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*source,*reference)},
                 new_native_denoises=0,new_confirmation_opened=0)


def terminal():
    source=ROOT/"fits/measured_42"
    matched=ROOT/"measured_stage_controls"
    a,b=[checked(p,"physical_leads.csv.gz") for p in (source,matched)]
    a=a.query("arm in ['hidden_aligned','clean_fields','hidden_parallel']")
    table=pd.concat((a,b),ignore_index=True)
    pairs=[(PAIR,n) for n in (*VARIANTS,"clean_fields","hidden_parallel")]
    pairs.extend((k,"clean_fields") for k in VARIANTS)
    settle(table,pairs,ROOT/"score/measured_stage_controls",(source,matched))


if __name__=="__main__":
    individual()
    terminal()
