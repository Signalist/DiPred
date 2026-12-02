"""Diagnose whether measuring the most recent prefix would restore its signed innovation."""
import json
from pathlib import Path

import numpy as np
import torch

from flow import sha
from .data import ROOT,Episodes
from .prefix_innovation_wave import BATCH,STEPS,descriptors,fit,prepare,short_model
from .residual_change_data import segments


@torch.inference_mode()
def measured(d,ds,seed):
    short=short_model(seed)
    by_file={r["file"]:r for r in ds.rows}
    blocks=[]
    for at in range(0,len(d["cases"]),8):
        batch=[dict(by_file[f],start=o) for f,o,_ in d["cases"][at:at+8]]
        seq=ds.load(batch,200)
        windows=[descriptors(short,segments(seq[:,:,t:t+20])) for t in range(0,200,20)]
        blocks.append(torch.stack(windows,1).flatten(0,1))
    states=torch.cat(blocks)
    assert torch.allclose(states[::10],d["state"][::10],atol=2.e-5,rtol=1.e-4)
    return dict(d,state=states)


def restrict(d,arm):
    s=d["state"].clone()
    if arm=="measured_magnitude":s[:,2:4]=s[:,2:4].abs()
    return dict(d,state=s)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    train_ds,dev_ds=(Episodes("dipred",r) for r in ("fit","dev"))
    for seed in (42,7):
        d,dev=(prepare(seed,r) for r in ("fit","dev"))
        td,vd=(measured(raw,ds,seed) for raw,ds in ((d,train_ds),(dev,dev_ds)))
        cond=np.array([c[2] for c in d["cases"]]);prob=np.array([1/(cond==v).sum() for v in cond]);prob/=prob.sum()
        rng=np.random.default_rng(seed+311)
        plan=[(10*rng.choice(len(cond),BATCH,p=prob)+rng.integers(0,10,BATCH)).tolist() for _ in range(STEPS)]
        for width,arms in ((16,("measured_signed","measured_magnitude")),(32,("signed","measured_signed"))):
            for arm in arms:
                train,valid=(d,dev) if arm=="signed" else (restrict(td,arm),restrict(vd,arm))
                fit(seed,arm,width,train,valid,plan)
        (ROOT/"results"/f"prefix_innovation_measured_{seed}.json").write_text(json.dumps(dict(
            code=sha(Path(__file__)),short_predictor=d["short_sha"],pool=d["pool"],fit=len(d["cases"]),
            dev=len(dev["cases"]),last_observed_physical_frame="window_start-1",deployable_after_first=False),indent=2)+"\n")
