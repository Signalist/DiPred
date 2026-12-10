"""Compare one tied-component readout and summarize the frozen cancellation identity."""

import pandas as pd

from acquire_poitiers import sha_file
from fit_direction_readout import ROOT
from fit_horizon_state import save_receipt
from fit_nested_ensemble import OUT
from physical_scores import fit_scores
from score_components import checked
from score_direction_readout import NAMES, curves
from score_nested_ensemble import FIXED, OLD, frozen_refs
from score_window import assert_common


def run():
    a = ROOT/"coherent/42_480"
    b = OUT/"42_480"
    refs, identity = frozen_refs()
    role = "ensemble_coherent"
    controls = ("ensemble_raw","ensemble_signed","ensemble_no_hidden")
    available = (*controls, *FIXED, *OLD)
    base = checked(b,"physical_leads.csv.gz").query("arm in @available")
    data = pd.concat((checked(a,"physical_leads.csv.gz"),base,refs),ignore_index=True)
    assert_common(data)
    target = ROOT/"score/coherent_42_480"
    target.mkdir(exist_ok=True,parents=True)
    table = fit_scores(data,[(role,k) for k in available],(240,480))
    table.to_csv(target/"paired.csv",index=False)
    attr = checked(a,"component_cancellation.csv.gz")
    values = ["anchor_mse","direct_only_mse","hidden_only_mse","complete_mse","cancellation",
              "direct_energy","hidden_energy"]
    split = ["terminal_medium","scope","region","rate"]
    grouped = attr.groupby(split+["file"])[values].mean().groupby(level=split).mean()
    all_cases = grouped.groupby(level=split[:-1]).mean()
    all_cases["cancellation_pct"] = 100*all_cases.cancellation/all_cases.anchor_mse
    for variant in ("direct_only","hidden_only","complete"):
        all_cases[variant+"_gain_pct"] = 100*(1-all_cases[variant+"_mse"]/all_cases.anchor_mse)
    grouped.to_csv(target/"by_rate.csv")
    all_cases.to_csv(target/"cancellation.csv")
    NAMES.update(ensemble_coherent="Tied terminal components")
    curves(data,target,480,set(data.arm))
    save_receipt(target,"receipt.json",code=sha_file(__file__),inputs={
        str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in (a,b,*identity)},
        new_native_denoises=0,new_confirmation_opened=0)
    print(table.query("rate==0 and view=='full' and metric=='mse' and checkpoint==480 and reference in @controls")
          [["scope","reference","effect_pct","file_lo","file_hi"]].round(4).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
