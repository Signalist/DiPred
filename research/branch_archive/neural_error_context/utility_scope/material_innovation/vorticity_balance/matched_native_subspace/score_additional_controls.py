"""Score nested scalar fitting, conditional probes and arbitrary output partitions."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from diagnose_matched_subspace import ROOT
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import old
from score_medium import phases
from score_window import assert_common

NAMES.update(direct_960="Long-budget point predictor",crossfit_native_outside="Source-held Native complement",
             infit_native_outside="In-fit Native complement",crossfit_history_outside="Source-held history comparison",
             native_outside_signed="Signed past-error conditioning",native_outside_absolute="Absolute past errors",
             native_outside_shifted="Mismatched observed errors",native_outside_motion="Observed motion",
             native_inside_signed="History subspace, signed",history_outside_signed="History direction, signed",
             randomized="Arbitrary rank-three output partition",structured="Observation-defined partition",
             shifted="Spatially shifted partition",unrestricted="Unrestricted two-field decoder")


def sets(kind):
    core=ROOT/kind
    data=checked(core,"physical_leads.csv.gz")
    ids=[core]
    if kind=="crossfit":
        pairs=[(a,"direct_960") for a in data.arm.unique() if a.startswith("crossfit_")]
        pairs += [(a,a.replace("crossfit_","infit_")) for a in data.arm.unique()
                  if a.startswith("crossfit_")]
        return data,pairs,ids,[0]
    if kind=="conditional":
        cross=ROOT/"crossfit"
        scalar=checked(cross,"physical_leads.csv.gz").query("arm in ('crossfit_native_outside','crossfit_history_outside')")
        ids.append(cross)
        data=pd.concat((data,scalar),ignore_index=True)
        pairs=[("native_outside_signed",a) for a in ("native_outside_absolute","native_outside_shifted",
                                                     "native_outside_motion","native_inside_signed","history_outside_signed",
                                                     "crossfit_native_outside","direct_960")]
        pairs+=[("native_inside_signed",a) for a in ("native_inside_absolute","native_inside_motion","direct_960")]
        return data,pairs,ids,[0]
    prior=ROOT/"structured"/"measured_42"
    active=checked(prior,"physical_leads.csv.gz").query("arm in ('structured','shifted','unrestricted')")
    ids.append(prior)
    data=pd.concat((data,active),ignore_index=True)
    pairs=[("randomized",a) for a in ("structured","shifted","unrestricted","input_anchor")]
    pairs.append(("shifted","unrestricted"))
    return data,pairs,ids,[240,480,960]


def score(kind):
    x,pairs,paths,steps=sets(kind)
    refs,previous=old()
    data=pd.concat((x,refs),ignore_index=True)
    assert_common(data)
    out=ROOT/"score"/kind
    out.mkdir(exist_ok=True,parents=True)
    stats=fit_scores(data,pairs,steps)
    stats.to_csv(out/"paired.csv",index=False)
    phases(data).to_csv(out/"file_scores.csv",index=False)
    curves(data,out,steps[-1],set(x.arm)&set(NAMES)|{"native","simple_refit"})
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
        str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*paths,*previous)},
        new_native_denoises=0,new_confirmation_opened=0)
    view=stats.query("scope=='measured_original' and view=='full' and metric=='mse' and rate==0")
    print(view[view.checkpoint.eq(steps[-1])][["arm","reference","effect_pct","group_lo","group_hi"]]
          .round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("kind",choices=("crossfit","conditional","randomized"))
    score(c.parse_args().kind)
