"""Reissue real records and audit four denoises and lawful input dependency."""
import time

import numpy as np
import pandas as pd
import torch

from issue_clock import ClockIssue
from clock_data import instances
from kinematics_data import device,physical,prepare
from phase_data import arm_spec,reports
from readout_data import frozen_state
from shared_directions import HERE


def audit_numerics(sample):
    changed=sample.clone()
    changed[:,:,0]+=.018
    from clock_data import motion_rate
    from direction_data import tiles
    # The registered local clock reads the recent four observed increments
    # and the final observed spatial field, independent of older frames.
    assert torch.equal(motion_rate(tiles(changed)),motion_rate(tiles(sample)))
    changed=sample.clone()
    changed[:,:,18]+=.018
    assert not torch.equal(motion_rate(tiles(changed)),motion_rate(tiles(sample)))


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32=True
    role="sim_validation"
    model=frozen_state()
    raw=prepare(role)
    x=raw["x"][:8].cuda().contiguous()
    audit_numerics(x[:1])
    out=[]
    for method,arm in (("clock","motion_both"),("phase","center_full")):
        handler=ClockIssue(method,"cylinder_high",42,arm)
        state=next(instances(role,model)) if method=="clock" else next(reports(role,model))
        if method=="clock":
            meta,source,c,y,scale,(u,frame,motion,nominal,phase,f,chi)=state
            v=motion
            assert torch.equal(source[:8],x)
        else:
            meta,c,y,scale,(shapes,_,f,history,nominal)=state
            u,v=shapes["center"]
            phase=nominal[None].expand(len(meta),-1,-1,-1,-1)
        assert meta[:8]==raw["meta"][:8]
        learned=handler.net(f,scale,phase)
        cached=physical(c+learned[...,0,None]*u+learned[...,1,None]*v)[:8]
        actual=handler(x)
        assert handler.native_calls==32
        truth=physical(y)[:8]
        delta=float((actual-cached).abs().max())
        risk=abs((actual-truth).square().mean().item()/(cached-truth).square().mean().item()-1)
        assert delta<.001 and risk<.004,(method,delta,risk)
        times=[]
        for i in range(4):
            torch.cuda.synchronize()
            start=time.monotonic()
            candidate=handler(x[:1])
            torch.cuda.synchronize()
            if i:
                times.append(1000*(time.monotonic()-start))
        assert handler.native_calls==4 and candidate.shape==(1,2,20,32,64) and candidate.isfinite().all()
        out.append(dict(method=method,scope="cylinder_high",arm=arm,max_physical_difference=delta,
                        relative_mse_drift=risk,denoises=handler.native_calls,warm_A100_ms=np.median(times),
                        observed_clock_boundary=True))
    pd.DataFrame(out).to_csv(HERE/"issue_audit.csv",index=False)


if __name__=="__main__":
    run()
