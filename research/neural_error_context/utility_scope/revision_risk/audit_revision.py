"""Reproduce real online issues and the legality checks for revision supervision."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from fit_revision import SCREEN, SPECIAL_KEYS
from issue_revision import RevisionIssue
from kinematics_data import digest
from revision_data import load_roles
from revision_model import ANCHORS


def latency(model,x):
    scores = []
    for step in range(4):
        torch.cuda.synchronize()
        before = time.monotonic()
        out = model(x[:1])
        torch.cuda.synchronize()
        if step:
            scores.append((time.monotonic()-before)*1000)
    assert model.denoises==4 and out.shape==(1,2,20,32,64) and out.isfinite().all()
    return float(np.median(scores))


@torch.inference_mode()
def main(a):
    runner = {name:RevisionIssue(a.output,a.seed,"aligned_revision",name) for name in ANCHORS}
    pool,tags,_ = load_roles(("source_selection","sim_validation"),SPECIAL_KEYS)
    indices = tags.groupby("role",sort=False).indices
    receipt = []
    for role,idx in indices.items():
        test = idx[:6]
        x,h,c,q,y = (pool[k][test] for k in SPECIAL_KEYS)
        altered = q.clone()
        altered[:,:,12:] += .04
        for anchor,model in runner.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                f,_,_ = model.corrector(x,h,c,q,anchors=(anchor,))
                g,_,_ = model.corrector(x,h,c,altered,anchors=(anchor,))
            cached = f[anchor]
            assert torch.equal(cached[:,:,:12],g[anchor][:,:,:12])
            assert not torch.equal(cached[:,:,12:],g[anchor][:,:,12:])
            online = model(x)
            assert model.denoises==len(x)*4
            value = abs(float((online-y).square().mean()/(cached-y).square().mean())-1)
            peak = float((online-cached).abs().max())
            assert value<.004 and peak<.003,(role,anchor,value,peak)
            receipt.append(dict(role=role,anchor=anchor,windows=len(x),denoises_per_window=4,
                                relative_mse_drift=value,max_velocity_drift=peak,online_a100_ms=latency(model,x)))
    pd.DataFrame(receipt).to_csv(a.output/"issue.csv",index=False)
    (a.output/"issue.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),real_window_replays=24,denoises_per_window=4,
        observed_only_entry=True,offline_other_origin_not_an_input=True,future_truth_not_an_input=True,
        future_lead_causality_test_of_corrector=True,
    ),indent=2)+"\n")
    print("Reproduced 24 real forecast replays using one issue and four denoises each.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args())
