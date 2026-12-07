"""Separate legal sign errors, amplitude errors and causal oracle persistence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt,verify
from sampling_context.score_context import boot,gain
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
BLOCK=32


def variants(frame):
    tiny=1e-12
    pred=frame.coefficient.to_numpy()
    energy=frame.proposal_energy.to_numpy()
    alignment=frame.alignment.to_numpy()
    true=(alignment/np.maximum(energy,tiny)).clip(-1,1)
    direction=np.sign(true)
    scale=np.abs(true)
    pred_sign=np.sign(pred)
    group=["scope","file","boundary","rate","fold","cell"]
    before=frame.assign(ideal=true).groupby(group,sort=False).ideal.shift(1)
    first=frame.assign(ideal=true).groupby(group,sort=False).ideal.transform("first").to_numpy()
    active=frame.block.to_numpy()>0
    assert np.array_equal(np.isfinite(before),active)
    # Chronological diagnostics continue to use the fit on the first target block.
    use_previous=np.where(active,np.sign(before.to_numpy())*np.abs(pred),pred)
    use_first=np.where(active,np.sign(first)*np.abs(pred),pred)
    previous_amp=np.where(active,pred_sign*np.abs(before.to_numpy()),pred)
    arms=dict(reference=np.zeros_like(pred),current_geometry=pred,oracle_true_sign=direction*np.abs(pred),
              oracle_true_amplitude=pred_sign*scale,oracle_both=true,
              oracle_first_sign=use_first,oracle_previous_sign=use_previous,oracle_previous_amplitude=previous_amp)
    base=frame.base.to_numpy()
    vals=[frame.assign(arm=k,mse=base-2*c*alignment+c*c*energy,coefficient=c,
                       twice_alignment=2*c*alignment,added_energy=c*c*energy) for k,c in arms.items()]
    score=pd.concat(vals,ignore_index=True)
    assert (score.mse>=-1e-9).all()
    return score


def run(role):
    raw=ROOT/"direction"/role
    receipt=verify(raw)
    table=pd.read_csv(raw/"tile_values.csv.gz")
    key=["scope","file","group","rate","boundary","fold","tile"]
    fit=table[table.arm.eq("fitted_geometry")].drop(columns="arm").sort_values(key).copy()
    oracle=table[table.arm.eq("oracle_true_direction")].set_index(key).mse.sort_index()
    assert not fit.duplicated(key).any()
    fit=fit.assign(block=fit.tile//BLOCK,cell=fit.tile%BLOCK)
    assert fit.groupby(["scope","file","rate","boundary","fold","cell"]).block.nunique().eq(5).all()
    trial=variants(fit)
    check=trial[trial.arm.eq("oracle_both")].set_index(key).mse.sort_index()
    parity=float(np.max(np.abs(oracle.to_numpy()-check.to_numpy())))
    np.testing.assert_allclose(oracle,check,rtol=1e-5,atol=4e-8)
    out=ROOT/"sign_ceiling"/role
    out.mkdir(exist_ok=True,parents=True)
    picks=["base","mse","twice_alignment","added_energy"]
    dims=["scope","group","file","rate","arm","block"]
    aggregate=trial.groupby(dims,as_index=False)[picks].mean()
    aggregate.to_csv(out/"block_file_scores.csv",index=False)
    formal=[]
    for value,x in (("full",aggregate),("later",aggregate[aggregate.block>=1]),("last",aggregate[aggregate.block==4])):
        for (scope,rate),g in x.groupby(["scope","rate"]):
            y=g.groupby(["group","file","arm"]).mse.mean().unstack()
            for arm in y:
                if arm=="reference":
                    continue
                for ref in ("reference","current_geometry") if arm!="current_geometry" else ("reference",):
                    formal.append(dict(scope=scope,rate=rate,span=value,arm=arm,reference=ref,**boot(y[[arm,ref]],gain)))
    effects=pd.DataFrame(formal)
    effects.to_csv(out/"paired.csv",index=False)
    trial.to_csv(out/"tile_decomposition.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",code=sha_file(__file__),source=sha_file(raw/"receipt.json"),
                 maximum_float64_vs_physical_float32_delta=parity,
                 source_code=receipt["code"],future_truth="explicit oracle diagnoses only; not deployable",
                 new_native_denoises=0,new_confirmation_opened=0)
    print(effects.query("scope=='measured_original' and span=='full' and reference=='reference'")
                 [["rate","arm","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=("mixed","measured"),default="mixed")
    args=p.parse_args()
    run(args.role)
