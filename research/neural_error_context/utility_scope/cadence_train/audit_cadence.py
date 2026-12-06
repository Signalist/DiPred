"""Verify actual physical issue, partner invariance and untouched labels on two measured rates."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from cadence_data import HERE,AMP,prepare,device,digest
from fit_cadence import ARMS,batching
from issue_cadence import CadenceIssue

def parameter_count(root):
    """Count each loaded neural parameter once across the issue's helper objects."""
    objects=set()
    params={}
    def visit(obj):
        if id(obj) in objects:
            return
        objects.add(id(obj))
        if isinstance(obj,torch.nn.Module):
            for p in obj.parameters():
                params[id(p)]=p.numel()
        elif isinstance(obj,dict):
            for value in obj.values():
                visit(value)
        elif isinstance(obj,(list,tuple)):
            for value in obj:
                visit(value)
        elif hasattr(obj,"__dict__") and not isinstance(obj,(torch.Tensor,type)):
            visit(vars(obj))
    visit(root)
    return sum(params.values())


@torch.inference_mode()
def run(steps,tested,output):
    output.mkdir(exist_ok=True,parents=True)
    device()
    pack=prepare("sim_validation")
    x=pack["x"][:8].cuda().contiguous()
    assert torch.equal(x[0,:,-1],x[1,:,-1])
    ok=pack["y"]
    report=[]
    for arm in tested:
        engine=CadenceIssue(arm,steps=steps)
        cached,targets=batching(pack,slice(0,8),arm)
        fresh,target=batching({**pack,"y":ok+.1},slice(0,8),arm)
        assert all(torch.equal(v,w) for v,w in zip(cached[:-1],fresh[:-1]))
        assert not torch.equal(targets,target)
        changed=[p.clone() if p is not None else p for p in cached]
        changed[2][1]+=.05
        with torch.autocast(device_type="cuda",dtype=AMP):
            reference=engine.model(*cached)
            independent=engine.model(*changed)
        assert torch.allclose(reference[0],independent[0],rtol=1e-6,atol=1e-7)
        assert not torch.equal(reference[1],independent[1])
        same_shape=engine(x)
        assert torch.equal(reference,same_shape),(arm,"matched batch")
        runtime=[]
        for k in range(4):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            actual=engine(x[:1].contiguous())
            torch.cuda.synchronize()
            if k:
                runtime.append(1000*(time.perf_counter()-t0))
        diff=(reference[:1]-actual).abs()
        physical_ref=(reference[:1]-targets[:1]).square().mean()
        physical_cold=(actual-targets[:1]).square().mean()
        fraction=float((physical_cold/physical_ref-1).abs())
        relative_rms=float((diff.square().mean()/physical_ref).sqrt())
        assert fraction < .005 and relative_rms < .005,(arm,fraction,relative_rms)
        assert engine.calls==(0 if arm=="history" else 4)
        report.append(dict(arm=arm,denoises=engine.calls,one_window_median_ms=np.median(runtime),
                           total_loaded_neural_parameters=parameter_count(engine),
                           fitted_parameters=parameter_count(engine.model),
                           exact_same_batch=True,max_delta=float(diff.max()),rms=float(diff.square().mean().sqrt()),
                           relative_cold_mse_delta=fraction,relative_cold_rms=relative_rms,input_sha=digest(x[:1]),
                           window_endpoint=pack["meta"][0]["raw_boundary"],device=torch.cuda.get_device_name()))
    pd.DataFrame(report).to_csv(output/"issue_audit.csv",index=False)
    (output/"input_checks.json").write_text(json.dumps(dict(partner_difference_no_effect_on_selected_window=True,
        labels_change_no_input=True,identical_observed_endpoint=True,verified_arms=list(tested)),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["erm","paired","agreement","history"])
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    run(a.steps,a.arms,a.output)
