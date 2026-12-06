"""Audit real-data inference, matched physical batches and the residual backtrace sign."""
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_adaptation import compare_support
from direction_data import physical
from episode_data import Support, prepare
from issue_material import MaterialIssue
from kinematics_data import HERE, device
from material_state import LAYOUT, backtrace, model_inputs
from run_material import dataset


@torch.inference_mode()
def audit():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    grid = torch.zeros((1,4,8,2), device="cuda")
    grid[...,0] = 2
    frame = torch.zeros((1,1,*LAYOUT), device="cuda")
    frame[0,0,5,10] = 1
    moved = [F.grid_sample(frame, backtrace(grid, reverse=reverse), padding_mode="border", align_corners=False)
             for reverse in (False, True)]
    assert [(a.argmax().item() % LAYOUT[1]) for a in moved] == [11,9]
    assert torch.allclose(backtrace(grid, True) + backtrace(grid, False), 2 * backtrace(grid * 0))
    p = dataset("sim_validation")
    raw = prepare("sim_validation")
    x = raw["x"][:8].cuda().contiguous()
    assert raw["meta"][:8] == p["meta"][:8]
    compare_support(x[:2], Support())
    values = {k: p[k][:8].cuda() for k in ("u","mag","odd","h","y","unit","kinematics","support_cross")}
    H, y = [physical(values[k]) for k in ("h", "y")]
    table = []
    for arm in ("material", "material_history"):
        file = HERE / "material_all" / f"{arm}_42_1200.pt"
        issue = MaterialIssue(file)
        args = model_inputs(values, slice(None), arm)
        full = issue(x)
        cache = H + physical(issue.net(*args))
        assert full.isfinite().all()
        v = issue.net(*args)
        other = [a.clone() for a in args]
        other[-1][1] += .04
        assert torch.equal(v[:1], issue.net(*other)[:1])
        times = []
        for i in range(4):
            torch.cuda.synchronize()
            start = time.monotonic()
            sample = issue(x[:1])
            torch.cuda.synchronize()
            if i:
                times.append(1000 * (time.monotonic() - start))
        mse = lambda q,t: (q-t).square().mean().item()
        relative = abs(mse(sample,y[:1])/mse(cache[:1],y[:1])-1)
        assert relative < .006, (arm, relative)
        drift = float((full-cache).abs().max())
        assert drift < 2e-4, (arm, drift)
        assert issue.denoises == (0 if arm == "material_history" else 4)
        table.append(dict(arm=arm, warm_A100_median_ms=np.median(times), native_denoises=issue.denoises,
                          cached_batch_max_drift=drift, cached_single_mse_fraction_drift=relative))
    pd.DataFrame(table).to_csv(HERE / "material_issue_audit.csv", index=False)


if __name__ == "__main__":
    audit()
