"""Diagnose overshoot and sign reversals for intact frozen terminal corrections."""

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_direction_readout import ROOT
from fit_horizon_state import save_receipt
from score_components import checked


def run():
    source = ROOT/"coherent/42_480"
    raw = checked(source,"component_cancellation.csv.gz")
    risk = raw.anchor_mse
    energy = raw.direct_energy+raw.hidden_energy-raw.cancellation
    assert (energy>0).all()
    inner = (risk+energy-raw.complete_mse)*.5
    assert np.all(inner.pow(2)<=risk*energy+1e-11)
    raw = raw.assign(
        intact_energy=energy,intact_alignment=inner,signed_scale=inner/energy,
        fixed_gain=risk-raw.complete_mse,positive_alignment=(inner>0),
        positive_oracle_gain=inner.clip(lower=0).pow(2)/energy,
        signed_oracle_gain=inner.pow(2)/energy,
        unit_oracle_gain=2*inner.abs()-energy,
    )
    measures = ["anchor_mse","intact_energy","intact_alignment","positive_alignment",
                "fixed_gain","positive_oracle_gain","signed_oracle_gain","unit_oracle_gain"]
    keys = ["terminal_medium","scope","region","rate"]
    per_file = raw.groupby(keys+["file"])[measures].mean()
    by_clock = per_file.groupby(level=keys).mean()
    pooled = by_clock.groupby(level=keys[:-1]).mean()
    for c in ("fixed_gain","positive_oracle_gain","signed_oracle_gain","unit_oracle_gain"):
        pooled[c+"_pct"]=100*pooled[c]/pooled.anchor_mse
    pooled["positive_windows_pct"]=100*pooled.positive_alignment
    pooled["aggregate_scale"]=pooled.intact_alignment/pooled.intact_energy
    out=ROOT/"coherent/oracle_intact"
    out.mkdir(exist_ok=True)
    raw.to_csv(out/"windows.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    per_file.to_csv(out/"by_original.csv")
    pooled.to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=sha_file(source/"receipt.json"),
                 uses_future_only_for_offline_decomposition=True,new_native_denoises=0,new_confirmation_opened=0)
    print(pooled.reset_index().query("region=='full'")
          [[*keys[:-1],"positive_windows_pct","aggregate_scale","fixed_gain_pct","positive_oracle_gain_pct","signed_oracle_gain_pct"]]
          .round(3).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
