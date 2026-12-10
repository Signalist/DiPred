"""Localize first-frame regressions with a signed error and correction-energy decomposition."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, HERE, ID, read
from fit_cylinder_state import OUT, SNAPSHOTS, predict, restore
from fit_material import set_device
from kinematics_data import digest
from learned_basis import field_from, tiles
from motion_controls import RESULTS as MOTION, SEEDS, transformed

RESULTS = HERE/"first_frame"
ARMS = ("native_k1","native_k4","parallel","motion_support","motion_only")


def per_segment(delta,error,sl):
    d,e = delta[:,:,sl],error[:,:,sl]
    means=(1,2,3,4)
    base=e.square().mean(means)
    proposed=(e-d).square().mean(means)
    energy=d.square().mean(means)
    dot=(d*e).mean(means)
    assert ((proposed-base)-(energy-2*dot)).abs().max()<1e-7
    scale=(dot/energy.clamp_min(1e-20)).clamp(0,1)
    oracle = (e-d*scale[:,None,None,None,None]).square().mean(means)
    m,n = tiles(d),tiles(e)
    local_energy=m.square().sum((3,4,5,6),keepdim=True)
    local_dot=(m*n).sum((3,4,5,6),keepdim=True)
    local_scale=local_dot/local_energy.clamp_min(1e-20)
    local = (e-field_from(m*local_scale)).square().mean(means)
    return torch.stack((base,proposed,energy,dot,scale,oracle,local),dim=1).cpu().numpy()


def main():
    set_device()
    RESULTS.mkdir(exist_ok=True)
    receipt = json.loads((MOTION/"receipt.json").read_text())
    magnitude = {int(k):v for k,v in receipt["input_scale"].items()}
    raw = []
    invariant = 0.
    for _,bank,index in read():
        if index.panel.iloc[0]=="fit":
            continue
        obs = {k:v for k,v in bank.items() if k!="y"}
        err = bank["y"]-bank[BASE]
        motion_observed=transformed(obs,index,"motion_only",magnitude)
        for seed in SEEDS:
            root=OUT/str(seed)
            p=json.loads((root/"receipt.json").read_text())
            for arm in ARMS:
                if arm=="motion_only":
                    native_arm="native_k4"
                    archive=receipt["parameters"]["motion_only"][str(seed)]
                    model=restore(native_arm,SNAPSHOTS[-1],MOTION/"motion_only"/str(seed),{"heads":{native_arm:archive}})
                    result=predict(model,motion_observed,index,native_arm)
                else:
                    model=restore(arm,SNAPSHOTS[-1],root,p)
                    result=predict(model,obs,index,arm)
                d=result-bank[BASE]
                if arm=="motion_support":
                    reset = predict(model,transformed(obs,index,"motion_reset",magnitude),index,"parallel")
                    invariant=max(invariant,float((reset[:,:,:1]-result[:,:,:1]).abs().max()))
                for segment,sl in (("first",slice(0,1)),("early5",slice(0,5)),("last5",slice(15,20))):
                    entries = per_segment(d,err,sl)
                    names=["base","actual","energy","signed_inner","best_nonnegative_scale","shrink_oracle","local_signed_oracle"]
                    metrics=pd.DataFrame(entries,columns=names)
                    rows=pd.concat([index[list(ID)].reset_index(drop=True),metrics],axis=1)
                    raw.append(rows.assign(seed=seed,arm=arm,segment=segment))
    # The vectorized reset uses different CUDA kernels than the sequential recurrence.
    assert invariant < 2e-4,invariant
    result=pd.concat(raw,ignore_index=True)
    assert len(result)==84*3*5*3
    result.to_csv(RESULTS/"signed_errors.csv",index=False)
    keys=["seed","panel","rate","file","arm","segment"]
    by=result.groupby(keys)[["base","actual","energy","signed_inner","best_nonnegative_scale",
                             "shrink_oracle","local_signed_oracle"]].mean()
    ends=by.groupby(level=["panel","rate","arm","segment"]).mean().reset_index()
    for name in ("actual","shrink_oracle","local_signed_oracle"):
        ends[f"{name}_gain_percent"]=100*(1-ends[name]/ends.base)
    ends.to_csv(RESULTS/"summary.csv",index=False)
    proof=dict(code=digest(Path(__file__)),motion=digest(MOTION/"receipt.json"),
               forecast_first_reset_max_abs=invariant,windows_by_arm_seed_segment=len(result),
               native_calls=0,independent_confirmation_opened=0)
    (RESULTS/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Verified signed first/late diagnostics and equivalent first reset",flush=True)


if __name__ == "__main__":
    main()
