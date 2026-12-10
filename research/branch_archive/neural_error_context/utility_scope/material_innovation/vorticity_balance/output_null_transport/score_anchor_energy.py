"""Contrast direction and correction energy under the two training-anchor exposures."""
import pandas as pd

from acquire_poitiers import sha_file
from capture_output_components import ROOT
from fit_horizon_state import save_receipt
from score_components import checked


def run():
    nested=ROOT/"intact_anchor/42"
    fully=ROOT/"anchor_exposure/42"
    a=checked(nested,"signed_utility.csv.gz").query("arm=='intact_row_transport'").assign(training_anchor="cross_fitted")
    b=checked(fully,"signed_utility.csv.gz").assign(training_anchor="identical_to_deployment")
    keys=["scope","region","checkpoint","rate","file","boundary"]
    compare=a.merge(b,on=keys,validate="one_to_one",suffixes=("_cross","_full"))
    assert len(compare)==len(a)==len(b)
    assert (compare.reference_mse_cross-compare.reference_mse_full).abs().max()<5e-9
    columns=["reference_mse","twice_alignment","energy","updated_mse"]
    z=pd.concat((a,b),ignore_index=True)
    grouping=["scope","region","checkpoint","rate","training_anchor"]
    v=z.groupby(grouping+["file"])[columns].mean().groupby(level=grouping).mean()
    summary=v.groupby(level=[0,1,2,4]).mean()
    summary=summary.assign(normalized_alignment_pct=100*summary.twice_alignment/summary.reference_mse,
                           normalized_energy_pct=100*summary.energy/summary.reference_mse,
                           absolute_gain_pct=100*(1-summary.updated_mse/summary.reference_mse))
    out=ROOT/"anchor_exposure"/"diagnosis"
    out.mkdir(exist_ok=True)
    v.to_csv(out/"by_clock.csv")
    summary.to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),references={
        "cross_fit":sha_file(nested/"receipt.json"),"aligned_fit":sha_file(fully/"receipt.json")},
        new_native_denoises=0,new_confirmation_opened=0)
    print(summary.reset_index().query("region=='whole' and checkpoint==480")
          [["scope","training_anchor","normalized_alignment_pct","normalized_energy_pct","absolute_gain_pct"]]
          .round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
