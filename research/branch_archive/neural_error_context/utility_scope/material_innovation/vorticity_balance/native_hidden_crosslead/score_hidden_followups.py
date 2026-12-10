"""Score same-window stage controls, dynamic projection, and different fitting media."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_band_state import STEPS
from fit_horizon_state import save_receipt
from physical_scores import fit_scores
from score_components import checked
from score_hidden import archives
from score_medium import METRICS,phases,within_stratum

ROOT=Path(__file__).resolve().parent
MAIN=ROOT/"fits/mixed_42"
MEASURED=ROOT/"fits/measured_42"
STAGE=ROOT/"stage_controls"
DYNAMIC=ROOT/"dynamic_fine"
PRIMARY="hidden_aligned"
DYN=("common_dynamic_hidden_aligned","common_dynamic_hidden_parallel","common_dynamic_clean_fields")


def settle(raw, pairs, out, citations, names=None):
    out.mkdir(exist_ok=True,parents=True)
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any()
    assert raw.groupby(key).lead.nunique().eq(20).all()
    score=fit_scores(raw,pairs,STEPS)
    score.to_csv(out/"paired.csv",index=False)
    within_stratum(raw,pairs).to_csv(out/"interval_paired.csv",index=False)
    originals=phases(raw)
    originals.to_csv(out/"file_scores.csv",index=False)
    originals.groupby(["scope","arm","checkpoint","rate"])[list(METRICS)].mean().to_csv(out/"absolute_scores.csv")
    if names is not None:
        curves=[]
        view=raw[raw.checkpoint.isin((0,960)) & raw.arm.isin(names)]
        for (scope,rate),p in view.groupby(["scope","rate"]):
            lead=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
            assert lead.index.tolist()==list(range(1,21))
            render(lead,names,out/f"{scope}_{rate}")
            curves.append(lead.reset_index().assign(scope=scope,rate=rate))
        assert len(list(out.glob("*.png")))==20 and all(Image.open(p).size==(1500,600) for p in out.glob("*.png"))
        pd.concat(curves,ignore_index=True).to_csv(out/"curves.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),
                 sources={str(x.relative_to(ROOT.parent)):sha_file(x/"receipt.json") for x in citations},
                 new_native_denoises=0,new_confirmation_opened=0)
    return score


def stages():
    a,b=[checked(p,"physical_leads.csv.gz") for p in (MAIN,STAGE)]
    refs=["hidden_aligned","clean_fields","hidden_parallel"]
    t=pd.concat((a.query("arm in @refs"),b),ignore_index=True)
    pairs=[(PRIMARY,"terminal_hidden"),(PRIMARY,"stage_direction_mismatch"),
           ("stage_direction_mismatch","terminal_hidden"),("terminal_hidden","clean_fields")]
    results=settle(t,pairs,ROOT/"score/stage_controls",(MAIN,STAGE))
    keep=results.query("metric=='mse' and checkpoint==960 and rate==0 and view=='full'")
    print(keep[["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
          .round(4).to_string(index=False),flush=True)


def orthogonal():
    actual=checked(DYNAMIC,"physical_leads.csv.gz")
    prior,paths=archives()
    historical=prior.query("arm in ['native','simple_refit','strong_fixed','joint_ref_mixed','measured_recurrent_seed']")
    reference=prior.query("arm=='complement_native' and seed==42 and checkpoint==960")
    cols=["scope","file","rate","boundary","lead"]
    fresh=actual.query("arm=='fixed_fine_reference'")
    witness=fresh.merge(reference,on=cols,validate="one_to_one")
    assert len(witness)==len(fresh)==len(reference)
    assert (witness.mse_x-witness.mse_y).abs().max()<2e-8
    all_data=pd.concat((actual,historical),ignore_index=True)
    pairs=[(a,b) for a in DYN for b in ("fixed_fine_reference","strong_fixed","joint_ref_mixed","measured_recurrent_seed")]
    pairs += [(DYN[0],DYN[1]),(DYN[0],DYN[2])]
    names={
        "native":"Native DiPred","simple_refit":"SimpleRes","strong_fixed":"Frozen strong direct",
        "fixed_fine_reference":"Frozen fine-grid reference",
        DYN[0]:"Dynamic hidden recurrence",DYN[1]:"Dynamic hidden parallel",DYN[2]:"Dynamic clean recurrence",
    }
    output=ROOT/"score/dynamic_fine"
    results=settle(all_data,pairs,output,(DYNAMIC,*paths),names)
    keep=results.query("metric in ['mse','dynamic','lag1','lag4'] and checkpoint==960 and rate==0 and view=='full'")
    print(keep.query("arm==@DYN[0]")[["scope","reference","metric","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
          .round(4).to_string(index=False),flush=True)


def roles():
    measured,mixed=[checked(p,"physical_leads.csv.gz") for p in (MEASURED,MAIN)]
    a=measured.assign(arm="measured_"+measured.arm)
    b=mixed.assign(arm="mixed_"+mixed.arm)
    union=pd.concat((a,b),ignore_index=True)
    pairs=[("measured_"+m,"mixed_"+m) for m in ("hidden_aligned","hidden_erased","clean_fields","hidden_parallel","hidden_mismatch")]
    settle(union,pairs,ROOT/"score/source_roles",(MEASURED,MAIN))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("section",choices=("stages","dynamic","roles"))
    a=p.parse_args()
    {"stages":stages,"dynamic":orthogonal,"roles":roles}[a.section]()
