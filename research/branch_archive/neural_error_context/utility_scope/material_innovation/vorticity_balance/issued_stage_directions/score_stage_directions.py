"""Compare issued stage directions with strongest matched 20-frame forecasts."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_episode import FITS
from fit_horizon_state import save_receipt
from fit_stage import ROOT
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves
from score_episode import REFS,old
from score_medium import phases
from score_window import assert_common

NAMES.update(stage_anchor="Frozen strong point",stage_updates="Issued stage directions",
             terminal_modes="Terminal physical directions",history_modes="Strict history directions",
             stage_reversed="Reversed physical stages",stage_free="Matched free decoder",
             coordinate_anchor="Frozen strong point",coordinate_history="Stage aligned to history",
             coordinate_displaced="Stage aligned to shifted history",coordinate_terminal="Stage aligned to terminal",
             projected_anchor="Frozen strong point",projected_signed="Stage signed observed response",
             projected_wrong="Stage energy-matched response",projected_absolute="Stage absolute observed response",
             oracle_stage_updates="Stage oracle",signed_stage_updates="Stage legal readout",
             motion_stage_updates="Stage motion readout",signed_terminal_modes="Terminal legal readout",
             signed_history_modes="History legal readout",signed_stage_reversed="Reversed stage legal readout",
             transported_anchor="Frozen strong point",transported_stage="Physical directional transport",
             transported_wrong="Wrong coordinate transport",transported_parallel="Parallel matched transport",
             transported_history="History direction transport")

FAMILIES={
    "source":("fits","stage_anchor",("stage_updates","history_modes","terminal_modes")),
    "coordinate":("coordinate","coordinate_anchor",("coordinate_history","coordinate_terminal")),
    "projected":("projected","projected_anchor",("projected_signed",)),
    "transport":("transport","transported_anchor",("transported_stage","transported_history")),
}


def anchors(table,mode):
    key=["scope","file","rate","boundary","lead","seed"]
    return table[table.arm.eq(mode)].set_index(key).mse.sort_index()


def main(family,role,seeds):
    refs,proofs=old()
    qualified={*REFS,"direct_moment","ridge_signed","ridge_mispaired","signed_patch","patch_match"}
    old_scope=ROOT.parent/"local_native_correspondence"
    if family=="probe":
        dirs=[ROOT/"probe"/role]
        first=checked(dirs[0],"physical_leads.csv.gz")
        priority=("oracle_stage_updates","signed_stage_updates")
        included={"stage_anchor","native","simple_refit","oracle_stage_updates","signed_stage_updates",
                  "signed_terminal_modes","signed_history_modes","signed_stage_reversed"}
        raw=first
        steps=[0]
        out=ROOT/"score"/f"probe_{role}"
    else:
        section,anchor,priority=FAMILIES[family]
        dirs=[ROOT/section/f"{role}_{n}" for n in seeds]
        first=pd.concat([checked(p,"physical_leads.csv.gz") for p in dirs],ignore_index=True)
        included=set(first.arm)|{"native","simple_refit","strong_fixed","direct_moment","measured_clock_reference"}
        steps=[240,480]
        out=ROOT/"score"/(f"{family}_{role}_"+"_".join(map(str,seeds)))
        direct=[FITS/f"{role}_prefix_{s}_480" for s in seeds]
        control=pd.concat([checked(p,"physical_leads.csv.gz") for p in direct],ignore_index=True)
        pd.testing.assert_series_equal(anchors(first,anchor),anchors(control,"episode_anchor"),rtol=1e-7,atol=1e-12)
        dirs.extend(direct)
        blocks=[first,control[control.arm.isin(("direct_moment","ridge_signed","ridge_mispaired"))]]
        if family!="source":
            root=[ROOT/"fits"/f"{role}_{s}" for s in seeds]
            if all((p/"receipt.json").exists() for p in root):
                earlier=pd.concat([checked(p,"physical_leads.csv.gz") for p in root],ignore_index=True)
                pd.testing.assert_series_equal(anchors(first,anchor),anchors(earlier,"stage_anchor"),rtol=1e-7,atol=1e-12)
                blocks.append(earlier[~earlier.arm.eq("stage_anchor")])
                dirs.extend(root)
                qualified.update(earlier.arm.unique())
        comparison=[old_scope/"signed"/f"{role}_{s}" for s in seeds]
        if all((p/"receipt.json").exists() for p in comparison):
            signed=pd.concat([checked(p,"physical_leads.csv.gz") for p in comparison],ignore_index=True)
            blocks.append(signed[signed.arm.eq("signed_patch")])
            dirs.extend(comparison)
        raw=pd.concat(blocks,ignore_index=True)
    data=pd.concat((raw,refs),ignore_index=True)
    assert_common(data)
    look=sorted(set(data.arm)&(qualified|set(first.arm)))
    pairs=[(a,b) for a in priority for b in look if b!=a and (not b.startswith("oracle") or a.startswith("oracle"))]
    result=fit_scores(data,pairs,steps)
    out.mkdir(exist_ok=True,parents=True)
    result.to_csv(out/"paired.csv",index=False)
    phases(data).to_csv(out/"file_scores.csv",index=False)
    curves(data,out,steps[-1],included&set(data.arm))
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (*dirs,*proofs)},
                 new_native_denoises=0,new_confirmation_opened=0)
    end=steps[-1]
    print(result.query("scope=='measured_original' and checkpoint==@end and view=='full' and rate==0 and metric=='mse'")
                [["arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("probe",*FAMILIES))
    parser.add_argument("role",choices=("mixed","measured"))
    parser.add_argument("--seeds",type=int,nargs="+",default=[42])
    a=parser.parse_args()
    main(a.family,a.role,a.seeds)
