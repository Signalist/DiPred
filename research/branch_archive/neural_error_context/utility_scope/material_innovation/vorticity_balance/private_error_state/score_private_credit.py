"""Pair each fully differentiable recurrence with its matched gradient-cut retrain."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_measured_scope import SEEDS, STEPS
from fit_private import OUT, ROOT
from physical_scores import fit_scores
from score_components import checked
from score_horizon import interval_raw, reference_table
from score_private import common_times

PAIRS = (("recurrent_seed","recurrent_stop"),("recurrent_stop","parallel_seed"),
         ("recurrent_stop","joint_by_rate_lead"),("recurrent_seed","parallel_seed"))
ARMS = ("recurrent_seed","parallel_seed","recurrent_seed_reset","recurrent_seed_erased")


def run():
    hit, frames, jobs = [], [], {}
    refs = reference_table()
    for seed in SEEDS:
        recent=OUT/"main"/str(seed)
        cut=OUT/"credit"/str(seed)
        u=checked(recent,"physical_leads.csv.gz").query("arm in @ARMS")
        v=checked(cut,"physical_leads.csv.gz").query("arm=='recurrent_stop'")
        f=pd.concat((u,v,refs),ignore_index=True)
        frames.append(pd.concat((u,v),ignore_index=True))
        hit.append(fit_scores(f,PAIRS,STEPS).assign(seed=seed))
        jobs[str(seed)] = {k: sha_file(d/"receipt.json") for k,d in (("full",recent),("cut",cut))}
        for i in range(4):
            a=recent/str(i)/"recurrent_seed"/"order.json"
            b=cut/str(i)/"recurrent_stop"/"order.json"
            assert sha_file(a)==sha_file(b)
    raw=pd.concat((*frames,refs),ignore_index=True)
    out=ROOT/"credit_score"
    out.mkdir(exist_ok=True)
    main=fit_scores(raw,PAIRS,STEPS)
    main.to_csv(out/"paired.csv",index=False)
    pd.concat(hit,ignore_index=True).to_csv(out/"seed_pairs.csv",index=False)
    interval_raw(raw,PAIRS).to_csv(out/"interval_paired.csv",index=False)
    common_times(raw,PAIRS).to_csv(out/"common_time_paired.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),sources=jobs,new_native_denoises=0,new_confirmation_opened=0)
    c=["scope","metric","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    print(main.query("view=='full' and rate==0 and checkpoint==480 and metric in ['mse','dynamic']")[c]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
