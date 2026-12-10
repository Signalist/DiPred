"""Verify that the constrained model can fit a fixed real-source microbatch."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_projection_limits import spatial_fit, squared
from block_data import HERE, assemble, direction, mixture, project
from fit_block_state import optimize
from fit_dynamic import setup
from fit_members import STAGES
from fit_phase import GZIP, save, trusted
from fit_shear_transfer import OUT as SHEAR
from kinematics_data import digest
from state_head import BlockHead, forecast, pack

OUT = HERE/"small_fit"


def run():
    OUT.mkdir(exist_ok=True)
    (rows,fields,points),_,alpha,weights,identity = assemble()
    ref = SHEAR/"42"
    trusted(ref,"draws.csv.gz")
    schedule = pd.read_csv(ref/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    first_draw = schedule[0]
    rows = rows.iloc[first_draw].reset_index(drop=True)
    bank = {k:v[first_draw] for k,v in fields.items()}
    endpoints = [p[first_draw] for p in points]
    y = bank["y"].cuda()
    p = pack(rows,bank,endpoints,alpha)
    scale = y.new_tensor(rows.domain.map(weights).to_numpy())
    fixed = np.tile(np.arange(len(rows)),(len(schedule),1))
    spec = OUT/"definition.json"
    write(spec,dict(data=identity,code=digest(Path(__file__)),source=[int(j) for j in first_draw],
                    steps=len(fixed),fitting_only=True,new_native_denoises=0,new_confirmation_opened=0))
    out = OUT/"trained"
    optimize(out,p,y,scale,fixed,"signed_recurrent",42,digest(spec))
    e = (y-p.anchor).double()
    u = direction((endpoints[1]-endpoints[0]).cuda().double())
    target = project(e,u)
    complete = spatial_fit(target,u)
    summary = rows[["file","domain","panel","member","origin","input_sha256"]].assign(
        anchor=squared(e).cpu().numpy(),projected=squared(target).cpu().numpy(),accessible=squared(complete).cpu().numpy())
    for j in STAGES:
        trusted(out,f"step{j}.pt")
        model = BlockHead(p.phase.shared.shape[1]).cuda().eval()
        model.load_state_dict(torch.load(out/f"step{j}.pt",map_location="cpu",weights_only=True))
        with torch.inference_mode():
            fit = squared(y-forecast(model,p,"signed_recurrent")).cpu().numpy()
        summary[f"mse_{j}"] = fit
        summary[f"fraction_{j}"] = (summary.anchor-fit)/summary.accessible
    summary.to_csv(OUT/"case_risks.csv.gz",index=False,compression=GZIP)
    save(OUT,definition=digest(spec),fit=digest(out/"receipt.json"),updates=len(fixed),cases=len(rows),
         new_native_denoises=0,new_confirmation_opened=0)
    print(summary.groupby("domain")[["anchor","accessible","mse_240","mse_480","fraction_480"]].mean().round(5).to_string())


if __name__=="__main__":
    setup()
    run()
