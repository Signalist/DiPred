"""Separate risk-target aggregation mismatch from a head's estimation error."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from fit_utility import HERE, SCREEN
from kinematics_data import device, digest
from local_data import load_pool
from rank_utility import ENDPOINTS
from readout_data import VALID
from utility_data import label, long_pairs


@torch.inference_mode()
def reductions(pool,unit):
    x,h,c,b,y = (pool[k] for k in ("x","h","combo","native","y"))
    pool_tile = lambda a: F.avg_pool3d(a.mean(1,keepdim=True),(1,8,8))
    r = pool_tile((h-y).square())
    e = torch.cat([pool_tile((a-y).square()) for a in (b,c)],1)
    true = (r-e)
    scale = r+e+unit**2
    local = label(h,c,b,y,unit)
    expected = true.mean((2,3,4))/scale.mean((2,3,4))
    privileged = (local*scale).sum((2,3,4))/scale.sum((2,3,4))
    assert (expected-privileged).abs().max()<2e-7
    last = x[:,:,-1:]
    activity = (last-x[:,:,-5:-4]).square()
    base = unit**2+pool_tile(activity)
    legal = base + torch.cat([pool_tile((a-h).square()) for a in (b,c)],1)
    return dict(true_global=expected,true_tile_uniform=local.mean((2,3,4)),
                true_tile_weighted_by_legal=(local*legal).sum((2,3,4))/legal.sum((2,3,4)))


def main():
    device()
    pool,table,identity = load_pool(VALID)
    meta = json.loads((SCREEN/"42/within_file.json").read_text())
    values = {k:v.cpu().numpy() for k,v in reductions(pool,meta["scale"]).items()}
    score = pd.DataFrame(long_pairs(table,values["true_global"]))
    for a,z in values.items():
        target = score.candidate.ne("native").astype(int).to_numpy()
        row = z[score["first"],target]-z[score["second"],target]
        truth = score.risk_a-score.risk_b
        score[a] = ((np.sign(row*truth)+1)*.5)
    path = SCREEN/"scores"
    score["reversal"] = score.risk_a.gt(0).ne(score.risk_b.gt(0))
    score.to_csv(path/"ideal_risk_reductions.csv.gz",index=False)
    results = []
    for name,z in (("all",score),("reversal",score[score.reversal])):
        f = z.groupby(["domain","file","candidate"])[list(values)].mean()
        results.append(f.groupby(level=["domain","candidate"]).mean().assign(scope=name))
    pd.concat(results).to_csv(path/"ideal_risk_summary.csv")
    (path/"ideal_risk_receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),input=identity,windows=len(table),pairs=len(score),
        ground_truth_used_only_for_diagnosis=True,legal_weight_uses_observations_and_issued_fields_only=True,
        new_denoises=0,
    ),indent=2)+"\n")
    print("Checked exact global and tile-normalized ordering on held physical outcomes.")


if __name__=="__main__":
    main()
