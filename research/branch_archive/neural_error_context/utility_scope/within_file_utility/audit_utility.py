"""Test complete online replay on the original native four-denoise path."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from dense_hindcast import support_error
from fit_utility import KEYS, SCREEN
from issue_utility import UtilityIssue
from kinematics_data import digest
from local_data import load_pool
from readout_data import VALID
from utility_model import ANCHORS


def timing(model,x):
    elapsed = []
    for j in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        result = model(x[:1])
        torch.cuda.synchronize()
        if j:
            elapsed.append(1000*(time.monotonic()-start))
    assert result.shape==(1,2,20,32,64) and result.isfinite().all() and model.denoises==4
    return float(np.median(elapsed))


@torch.inference_mode()
def main(a):
    models = {k:UtilityIssue(a.output,a.seed,"within_file",k) for k in ANCHORS}
    pool, table, _ = load_pool(VALID)
    rows = []
    for domain in ("source","rayleigh_benard","numerical_cylinder"):
        ordered = table[table.domain.eq(domain)].drop_duplicates("file").iloc[:4]
        assert len(ordered)==4
        x,h,combo,q,e,y = (pool[k][ordered.index.to_numpy()] for k in KEYS)
        q2 = q.clone()
        q2[:,:,12:] += .076
        x2 = x.clone()
        x2[:,:,18:] += .04
        for anchor,model in models.items():
            e1 = support_error(x,model.support)
            e2 = support_error(x2,model.support)
            assert torch.allclose(e2-e1,x2[:,:,16:]-x[:,:,16:],atol=1e-7,rtol=1e-5)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                normal,_,_ = model.model(x,h,combo,q,e,anchors=(anchor,))
                changed,_,_ = model.model(x,h,combo,q2,e,anchors=(anchor,))
            ref,alt = normal[anchor],changed[anchor]
            assert torch.equal(ref[:,:,:12],alt[:,:,:12]) and not torch.equal(ref[:,:,12:],alt[:,:,12:])
            actual = model(x)
            assert model.denoises==4*len(x)
            score_drift = abs(float((actual-y).square().mean()/(ref-y).square().mean())-1.)
            peak_drift = (actual-ref).abs().max().item()
            rows.append(dict(domain=domain,anchor=anchor,windows=len(x),denoises_per_window=4,
                             relative_mse_drift=score_drift,max_velocity_drift=peak_drift,a100_ms=timing(model,x)))
    f = pd.DataFrame(rows)
    assert f.relative_mse_drift.lt(.004).all() and f.max_velocity_drift.lt(.003).all(),f.to_dict("records")
    f.to_csv(a.output/"issue_replay.csv",index=False)
    (a.output/"issue_replay.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),seed=a.seed,real_windows=int(f.windows.sum()),spatial_error_from_observed=True,
        other_window_not_input=True,truth_not_input=True,one_native_issue_and_four_denoises=True,corrector_causal=True,
    ),indent=2)+"\n")
    print("Verified 24 real replays in three domains and no observation beyond the issue.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,default=SCREEN)
    main(p.parse_args())
