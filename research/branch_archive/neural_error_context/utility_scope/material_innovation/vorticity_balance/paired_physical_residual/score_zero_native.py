"""Compare fully history-only and Native-dependent factorized forecasts."""
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_episode import REFS, old
from score_medium import phases
from score_window import assert_common
from zero_native import ROOT, NAME

NAMES.update(canonical_signed="Native plus shared and individual states",factor_anchor="Frozen Native-dependent point",
             strict_history_anchor="Frozen history ensemble",strict_history_factor="Strictly history-only states")


def main():
    native=ROOT/"factor"/"measured_42"
    history=ROOT/"strict_history"
    old_points,other=old()
    data=pd.concat([checked(p,"physical_leads.csv.gz") for p in (native,history)]+[old_points],ignore_index=True)
    assert_common(data)
    legal=set(data.arm)
    extra=("factor_anchor","strict_history_anchor",NAME,"canonical_without_explicit_native")
    pairs={(a,b) for a in ("canonical_signed",NAME,"factor_anchor") for b in (*extra,*REFS) if b in legal and a!=b}
    matched=fit_scores(data,sorted(pairs),[240,480])
    where=ROOT/"score"/"strict_history_factor"
    where.mkdir(exist_ok=True,parents=True)
    matched.to_csv(where/"paired.csv",index=False)
    phases(data).to_csv(where/"file_scores.csv",index=False)
    curves(data,where,480,{"canonical_signed","factor_anchor","strict_history_anchor",NAME,"native","simple_refit",
                           "strong_fixed","measured_clock_reference"})
    save_receipt(where,"receipt.json",code=sha_file(__file__),new_native_denoises=0,new_confirmation_opened=0,
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (native,history,*other)})
    q=matched.query("checkpoint==480 and view=='full' and metric=='mse' and rate==0")
    print(q[q.reference.isin(extra)][["scope","arm","reference","effect_pct","group_lo","group_hi"]]
          .round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
