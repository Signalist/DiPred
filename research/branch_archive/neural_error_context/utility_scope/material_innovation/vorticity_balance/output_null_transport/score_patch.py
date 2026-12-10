"""Evaluate all actual residual forecasts on matched held originals."""
import argparse

import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt
from fit_patch import OUT,ROOT,ROLES,STEPS
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES,curves,frozen_refs
from score_medium import METRICS,phases
from score_window import assert_common

NAMES.update(patch_anchor="Frozen Native remainder",row_physical="Terminal row space",
             center_hidden="Terminal center features",null_hidden="Terminal null space",
             null_residual="Conditioned terminal null space",null_donor="Misplaced null-space control",
             null_signed="Null space and signed history",null_unsigned="Null space and unsigned history",
             transport_anchor="Frozen Native remainder",null_transport="Forward transport",
             null_static="Stationary patch",null_reverse="Reversed transport",row_transport="Output row transport",
             subspace_anchor="Frozen Native remainder",shared_signed="Shared signed modes",
             high_response="Largest fitted modes",opposing_signed="Opposing signed modes",
             source_variance="Largest feature-variance modes")
REFERENCES=("native","simple_refit","strong_fixed","complement_native","measured_hidden_reference",
            "measured_clock_reference","published_combination","ordinary_ridge","empirical_replayed")
REGISTER={
    "patch":("null_residual","null_signed","row_physical","patch_anchor",
             ("null_hidden","center_hidden","null_donor","null_unsigned")),
    "transport":("null_transport","row_transport","null_static","transport_anchor",("null_reverse",)),
    "agreement":("shared_signed","high_response","source_variance","subspace_anchor",("opposing_signed",)),
}


def run(kind,role,seeds,steps,quick):
    if kind=="patch":
        locations=[OUT/f"{role}_{s}_{steps}" for s in seeds]
        run_name=f"patch_{role}"
    else:
        locations=[ROOT/kind/f"{s}_{steps}" for s in seeds]
        run_name=kind
    parts=[checked(f,"physical_leads.csv.gz") for f in locations]
    references,origin=frozen_refs()
    study=pd.concat((*parts,references),ignore_index=True)
    assert_common(study)
    primary,other,control,anchor,variants=REGISTER[kind]
    current=set(parts[0].arm)
    keep=tuple(k for k in (primary,other,control,*variants) if k in current)
    control_pairs=[(a,b) for i,a in enumerate(keep) for b in keep[i+1:] if a!=b]
    pairs=control_pairs+[(a,b) for a in keep for b in (anchor,*REFERENCES) if a!=b]
    if quick:
        pairs=[(a,b) for a,b in pairs if a in (primary,other,control) and (b in (anchor,*variants,primary,other,control)
                                                                      or b in ("complement_native","measured_clock_reference"))]
    checkpoints=[p for p in STEPS if p<=steps]
    out=ROOT/"score"/(run_name+"_"+"_".join(map(str,seeds))+f"_{steps}"+("_compact" if quick else ""))
    out.mkdir(exist_ok=True,parents=True)
    pairs=sorted(set(pairs))
    relative=fit_scores(study,pairs,checkpoints)
    relative.to_csv(out/"paired.csv",index=False)
    files=phases(study)
    files.to_csv(out/"file_scores.csv",index=False)
    levels=["scope","arm","checkpoint","rate"]
    files.groupby(levels)[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    by_seed=study.groupby([*levels,"seed","file"])[list(METRICS)].mean().groupby(level=[0,1,2,3,4]).mean()
    by_seed.to_csv(out/"seed_absolute_scores.csv")
    physics=pd.concat([checked(p,"signed_utility.csv.gz") for p in locations],ignore_index=True)
    keys=["scope","arm","checkpoint","region","rate"]
    fields=["reference_mse","twice_alignment","energy","updated_mse"]
    physics.groupby(keys+["file"])[fields].mean().groupby(level=keys).mean().to_csv(out/"signed_utility.csv")
    labels=set(keep)|{anchor,"native","simple_refit","strong_fixed","measured_clock_reference"}
    curves(study,out,steps,labels)
    save_receipt(out,"receipt.json",code=sha_file(__file__),inputs={
                 str(f.relative_to(ROOT.parent)):sha_file(f/"receipt.json") for f in (*locations,*origin)},
                 new_native_denoises=0,new_confirmation_opened=0)
    print(relative.query("rate==0 and view=='full' and metric=='mse' and checkpoint==@steps and arm==@primary")
          [["scope","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=tuple(REGISTER))
    parser.add_argument("--role",choices=ROLES,default="mixed")
    parser.add_argument("--seeds",type=int,nargs="+",choices=(42,7,109),default=[42])
    parser.add_argument("--steps",type=int,choices=STEPS,default=480)
    parser.add_argument("--compact",action="store_true")
    x=parser.parse_args()
    run(x.kind,x.role,x.seeds,x.steps,x.compact)
