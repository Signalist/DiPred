"""Compare output-row transport controls and intact-anchor training exposure."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_motion_patch import OUT,ROOT
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves,frozen_refs
from score_medium import METRICS
from score_window import assert_common

REFS=("native","simple_refit","strong_fixed","ordinary_ridge","empirical_replayed","published_combination",
      "complement_native","measured_clock_reference")
NAMES.update(row_transport="Forward transport of terminal velocity rows",row_static="Stationary terminal velocity rows",
             row_reverse="Reverse transport of terminal velocity rows",row_misplaced="Misplaced terminal velocity rows",
             transport_anchor="Frozen Native remainder",intact_measured_anchor="Frozen complete measured terminal forecast",
             intact_row_transport="Cross-fit anchor training",intact_null_transport="Cross-fit null transport",
             intact_null_static="Cross-fit stationary null",intact_full_exposure="Full-source anchor training")


def run(kind,seeds):
    fixed,origin=frozen_refs()
    if kind=="row":
        raw=(ROOT/"row_controls"/str(s) for s in seeds)
        ref=[OUT/f"{s}_480" for s in seeds]
        tables=[checked(q,"physical_leads.csv.gz").query("arm in ['row_transport','transport_anchor']") for q in ref]
        arms=("row_transport",)
        controls=("row_static","row_reverse","row_misplaced","transport_anchor")
    else:
        raw=[ROOT/"intact_anchor"/"42"]
        ref=[ROOT/"anchor_exposure"/"42"]
        tables=[checked(ref[0],"physical_leads.csv.gz")]
        arms=("intact_full_exposure","intact_row_transport","intact_null_transport","intact_null_static")
        controls=("intact_measured_anchor","intact_row_transport")
    candidates=list(raw)
    study=pd.concat((*(checked(q,"physical_leads.csv.gz") for q in candidates),*tables,fixed),ignore_index=True)
    assert_common(study)
    selected=[(a,b) for a in arms for b in (*controls,*REFS) if a!=b]
    out=ROOT/"score"/(kind+"_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True,parents=True)
    ans=fit_scores(study,selected,[240,480])
    ans.to_csv(out/"paired.csv",index=False)
    groups=["scope","arm","checkpoint","rate","seed","file"]
    abs_values=study.groupby(groups)[list(METRICS)].mean().groupby(level=list(range(len(groups)-1))).mean()
    abs_values.to_csv(out/"seed_absolute.csv")
    curves(study,out,480,set((*arms,*controls,"native","simple_refit","strong_fixed","measured_clock_reference")))
    save_receipt(out,"receipt.json",inputs={str(q.relative_to(ROOT.parent)):sha_file(q/"receipt.json")
                 for q in (*candidates,*ref,*origin)},code=sha_file(__file__),new_native_denoises=0,new_confirmation_opened=0)
    mask=ans.query("rate==0 and checkpoint==480 and metric=='mse' and view=='full' and scope=='measured_original'")
    print(mask[["scope","arm","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("row","intact"))
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    t=p.parse_args()
    run(t.kind,t.seeds)
