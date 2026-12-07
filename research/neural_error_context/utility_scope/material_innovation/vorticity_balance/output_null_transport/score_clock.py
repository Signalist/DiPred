"""Score common physical lead supervision and its false-pair control."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_clock_transport import MODES,OUT,ROOT,STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves,frozen_refs
from score_window import assert_common

NAMES.update(clock_transport_anchor="Frozen Native remainder",
             motion_clock_ordinary="Forward transport",
             motion_clock_shared="Forward transport with shared-clock training",
             motion_clock_wrong="Mismatched-clock training",
             static_clock_shared="Stationary patch with shared-clock training")

def run(roles):
    previous,proof=frozen_refs()
    refs=("native","simple_refit","strong_fixed","complement_native","measured_clock_reference","ordinary_ridge",
          "published_combination","empirical_replayed")
    core=("motion_clock_shared","static_clock_shared")
    for role in roles:
        folders=OUT/f"{role}_42"
        points=checked(folders,"physical_leads.csv.gz")
        data=pd.concat((points,previous),ignore_index=True)
        assert_common(data)
        needs="clock_transport_anchor"
        pairs=[(a,b) for a in core for b in (*MODES,needs,*refs) if a!=b]
        pairs.extend([("motion_clock_ordinary",needs),("motion_clock_wrong",needs)])
        p=ROOT/"score"/f"clock_{role}_42"
        p.mkdir(exist_ok=True,parents=True)
        results=fit_scores(data,pairs,STEPS)
        results.to_csv(p/"paired.csv",index=False)
        labels={*MODES,needs,"native","simple_refit","strong_fixed","measured_clock_reference"}
        curves(data,p,480,labels)
        save_receipt(p,"receipt.json",code=sha_file(__file__),inputs={
                     str(q.relative_to(ROOT.parent)):sha_file(q/"receipt.json") for q in (folders,*proof)},
                     new_native_denoises=0,new_confirmation_opened=0)
        look=results.query("rate==0 and checkpoint==480 and metric=='mse' and arm=='motion_clock_shared'")
        print(role,look[["scope","view","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles",nargs="+",choices=("mixed","measured"),default=["mixed","measured"])
    option=parser.parse_args()
    run(option.roles)
