"""Score mixed-state ablations, scaled coordinates, and equal-seed medium replicates."""

import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_medium_transfer import OUT as FIT,ROLES,ROOT,STEPS
from physical_scores import fit_scores
from score_components import checked
from score_external import GZIP
from score_medium import ordered_pairs,phases,pictures,within_stratum

BASE=ROOT/"score/42"


def controls():
    main=checked(BASE,"physical_leads.csv.gz")
    left=ROOT/"controls/42"
    right=ROOT/"scaled"
    raw=pd.concat((main,checked(left,"physical_leads.csv.gz"),checked(right,"physical_leads.csv.gz")),ignore_index=True)
    a="mixed_recurrent_seed"
    pairs=[(a,b) for b in ("mixed_recurrent_motion","mixed_recurrent_stop","mixed_immediate_query")]
    pairs += [("mixed_parallel_seed","mixed_immediate_query")]
    for r in ("measured_recurrent_seed","numerical_recurrent_seed","mixed_recurrent_seed","mixed_parallel_seed"):
        pairs.extend(((r+"_scaled",r),(r+"_scaled","strong_fixed"),(r+"_scaled","joint_ref_mixed")))
    pairs.extend((("mixed_recurrent_seed_scaled","measured_recurrent_seed_scaled"),
                  ("mixed_recurrent_seed_scaled","numerical_recurrent_seed_scaled"),
                  ("mixed_recurrent_seed_scaled","mixed_parallel_seed_scaled")))
    folder=ROOT/"extended_score"
    folder.mkdir(exist_ok=True)
    fit_scores(raw,pairs,STEPS).to_csv(folder/"paired.csv",index=False)
    within_stratum(raw,pairs).to_csv(folder/"interval_paired.csv",index=False)
    phases(raw).to_csv(folder/"original_scores.csv",index=False)
    save_receipt(folder,"receipt.json",code=sha_file(__file__),
                 inputs={p.parent.name+"/"+p.name:sha_file(p/"receipt.json") for p in (BASE,left,right)},
                 new_native_denoises=0,new_confirmation_opened=0)


def replicates():
    folder=ROOT/"score/medium_42_7_109"
    folder.mkdir(exist_ok=True)
    first=checked(BASE,"physical_leads.csv.gz")
    fixed=first.query("checkpoint==0").assign(seed=0)
    modes={r+"_recurrent_seed" for r in ROLES}
    frames=[]
    for seed in (42,7,109):
        p=FIT/str(seed)
        rows=checked(p,"physical_leads.csv.gz").query("arm in @modes")
        assert set(rows.arm)==modes and rows.seed.eq(seed).all()
        frames.append(rows)
    raw=pd.concat((*frames,fixed),ignore_index=True)
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    pairs=ordered_pairs(raw)
    fit_scores(raw,pairs,STEPS).to_csv(folder/"paired.csv",index=False)
    info=[]
    for seed,source in zip((42,7,109),frames):
        paired=fit_scores(pd.concat((source,fixed),ignore_index=True),pairs,(960,))
        info.append(paired.assign(seed=seed))
    pd.concat(info,ignore_index=True).to_csv(folder/"seed_paired.csv",index=False)
    within_stratum(raw,pairs).to_csv(folder/"interval_paired.csv",index=False)
    phases(raw).to_csv(folder/"original_scores.csv",index=False)
    raw.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pictures(raw,folder)
    save_receipt(folder,"receipt.json",code=sha_file(__file__),baseline=sha_file(BASE/"receipt.json"),
                 fits={str(s):sha_file(FIT/str(s)/"receipt.json") for s in (42,7,109)},
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("controls","replicates"))
    o=p.parse_args()
    (controls if o.mode=="controls" else replicates)()
