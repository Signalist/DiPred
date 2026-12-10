"""Audit real-window ownership, temporal causality, and cold issue equivalence."""
import json
import time

import numpy as np
import pandas as pd
import torch

from stage_data import HERE,device,bundle,prepare,AMP
from stage_model import batch,StageField
from stage_addition import overlay
from issue_stage import NativeStageIssue
from state_data import digest


@torch.inference_mode()
def run():
    device()
    old,maps=prepare("source_selection")
    y=old["y"]
    physical=bundle("source_selection")["data"][0][:1].cuda()
    real={**old,**maps}
    f,target=batch(real,slice(0,1),"stage")
    held,perturbed=batch({**real,"y":y+.1},slice(0,1),"stage")
    assert not torch.equal(target,perturbed)
    assert all(torch.equal(a,b) for a,b in zip(f,held))
    seed=StageField("stage").cuda().eval()
    assert torch.equal(seed(*f),f[3])
    seed.core.output[-1].weight.normal_(std=.025)
    late_q=f[2].clone()
    late_s=f[-1].clone()
    late_q[:,12:]+=.14
    late_s[:,12:]-=.11
    original=seed(*f)
    altered=seed(f[0],f[1],late_q,f[3],f[4],late_s)
    assert torch.equal(original[:,:,:12],altered[:,:,:12])
    assert not torch.equal(original[:,:,12:],altered[:,:,12:])

    runs=[]
    for arm,additive in (("stage",False),("final",False),("last",False),("shifted",False),("history",False),
                         ("stage",True),("final",True)):
        model=NativeStageIssue(arm,additive=additive)
        if additive:
            hist,values=overlay("source_selection")
            z={**hist,**values}
        else:
            z=real
        inputs,_=batch(z,slice(0,1),arm)
        with torch.autocast(device_type="cuda",dtype=AMP):
            archived=model.readout(*inputs)
        ms=[]
        for k in range(5):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            field=model(physical)
            torch.cuda.synchronize()
            if k:
                ms.append(1000*(time.perf_counter()-t0))
        assert model.calls==(0 if arm=="history" else 4)
        diff=field-archived
        maximum=float(diff.abs().max())
        rms=float(diff.square().mean().sqrt())
        assert maximum<1.5e-4 and rms<1.5e-5,(arm,additive,maximum,rms)
        runs.append(dict(arm=arm,additive=additive,issue_ms=np.median(ms),max_delta=maximum,rms_delta=rms,
                         denoises=model.calls,device=torch.cuda.get_device_name(),observation=digest(physical)))
    pd.DataFrame(runs).to_csv(HERE/"issue_audit.csv",index=False)
    (HERE/"input_checks.json").write_text(json.dumps(dict(target_intervention_invariant=True,
            later_query_no_earlier_change=True,neutral_at_initialization=True,tests=7),indent=2)+"\n")

if __name__=="__main__":
    run()
