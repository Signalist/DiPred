"""Distinguish a short optimization budget from the constrained decoder ceiling."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_projection_limits import spatial_fit, squared
from block_data import HERE, assemble, direction, project
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_small_check import OUT as BEFORE
from kinematics_data import digest
from state_head import BlockHead, forecast, pack

OUT = HERE/"small_continuation"
STEPS = (960,1440)


def run():
    OUT.mkdir(exist_ok=True)
    import json

    checkpoint = BEFORE/"trained"
    trusted(checkpoint,"step480.pt")
    source = json.loads((BEFORE/"definition.json").read_text())
    cases = np.asarray(source["source"])
    (rows,data,points),_,alpha,weights,identity = assemble()
    rows = rows.iloc[cases].reset_index(drop=True)
    data = {k:v[cases] for k,v in data.items()}
    points = [v[cases] for v in points]
    p = pack(rows,data,points,alpha)
    y = data["y"].cuda()
    scale = y.new_tensor(rows.domain.map(weights).to_numpy())
    model = BlockHead(p.phase.shared.shape[1]).cuda()
    model.load_state_dict(torch.load(checkpoint/"step480.pt",map_location="cpu",weights_only=True))
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    idx = torch.arange(len(y),device=y.device)
    raw_error = (y-p.anchor).double()
    unit = direction((points[1]-points[0]).cuda().double())
    target = spatial_fit(project(raw_error,unit),unit)
    levels = rows[["domain","panel","file","member","origin","input_sha256"]].assign(
        anchor=squared(raw_error).cpu().numpy(),accessible=squared(target).cpu().numpy())
    trace = []
    for step in range(481,STEPS[-1]+1):
        prediction,d,_ = model(p,idx,"signed_recurrent")
        loss = (squared(y-prediction)/scale).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        n = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        opt.step()
        trace.append((step,loss.item(),n.item(),d.square().mean().item()))
        if step in STEPS:
            torch.save(model.state_dict(),OUT/f"step{step}.pt")
            model.eval()
            fit = squared(y-forecast(model,p,"signed_recurrent")).cpu().numpy()
            model.train()
            levels[f"mse_{step}"] = fit
            levels[f"fraction_{step}"] = (levels.anchor-fit)/levels.accessible
    t = pd.DataFrame(trace,columns=("step","objective","gradient","action_energy"))
    assert np.isfinite(t.to_numpy()).all()
    levels.to_csv(OUT/"case_risks.csv.gz",index=False,compression=GZIP)
    t.to_csv(OUT/"continuation.csv",index=False)
    write(OUT/"definition.json",dict(code=digest(Path(__file__)),data=identity,previous=digest(BEFORE/"receipt.json"),
                                       optimizer_reinitialized=True,frozen_cases=source["source"],checkpoints=STEPS))
    save(OUT,definition=digest(OUT/"definition.json"),updates=len(t),new_native_denoises=0,new_confirmation_opened=0)
    print(levels.groupby("domain")[[f"fraction_{j}" for j in STEPS]].mean().round(5).to_string())


if __name__=="__main__":
    setup()
    run()
