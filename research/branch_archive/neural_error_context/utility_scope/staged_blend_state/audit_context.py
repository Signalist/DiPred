"""Quantify what the signed-context controls preserve and perturb."""

from pathlib import Path

import pandas as pd
import torch

from blend_data import HERE, load_issued
from fit_phase import GZIP, save
from fit_phase_order import reflect_pairs
from kinematics_data import digest
from replay_sim import cache_issued

OUT=HERE/"context_audit"


def process(raw,rows,kind):
    e,m=(raw[k].double() for k in ("signed","motion"))
    reflect=reflect_pairs(e)
    unsigned=e.abs()
    axes=(1,2,3,4)
    energy=e.square().mean(axes)
    gram=e.mean(2,keepdim=True).square().mean(axes)
    assert torch.isfinite(energy).all()
    torch.testing.assert_close(reflect.norm(dim=1),e.norm(dim=1),atol=2e-9,rtol=2e-8)
    torch.testing.assert_close(e.mean(2),reflect.mean(2),atol=2e-9,rtol=2e-7)
    denom=energy.clamp_min(1e-20)
    scores={"support_energy":energy,"signed_mean_energy":gram,"signed_mean_share":gram/denom,
            "reflected_perturbation_ratio":(e-reflect).square().mean(axes)/denom,
            "unsigned_perturbation_ratio":(e-unsigned).square().mean(axes)/denom,
            "motion_perturbation_ratio":(e-m).square().mean(axes)/denom}
    return rows[["domain","panel","file","origin","rate","input_sha256"]].assign(
        scope=kind,**{k:v.numpy() for k,v in scores.items()}),list(scores)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    results,stamps=[],{}
    for kind in ("source","development","simulation"):
        if kind=="simulation":
            rows,raw=cache_issued()
            source=digest(HERE/"simulation_replay"/"issue"/"receipt.json")
        else:
            rows,raw,source=load_issued(kind)
        record,metrics=process(raw,rows,kind)
        results.append(record)
        stamps[kind]=source
    d=pd.concat(results,ignore_index=True)
    d.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    v=d.groupby(["scope","domain","panel","rate","file"])[metrics].mean()
    q=v.groupby(level=[0,1,2,3]).mean().reset_index()
    q.to_csv(OUT/"file_equal.csv",index=False)
    save(OUT,code=digest(Path(__file__)),sources=stamps,read_only_measurements=True,
         new_native_denoises=0,new_confirmation_opened=0)
    print(q.query('domain in ["numerical_cylinder","numerical_controlled_cylinder"]')[
          ["scope","domain","rate","signed_mean_share","reflected_perturbation_ratio","unsigned_perturbation_ratio"]].round(4).to_string(index=False))
