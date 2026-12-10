"""Compare the actual cold issue with the same physical window in the prior cache."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from direction_data import HERE,device,load,prepare,physical
from issue_alignment import SignedIssue
from alignment_inputs import model_inputs
from state_data import digest

@torch.inference_mode()
def run(out,arms,steps):
    device()
    torch.backends.cudnn.allow_tf32=True
    p=load("sim_validation")
    raw=prepare("sim_validation")
    x=raw["x"][:8].cuda()
    y=physical(p["y"][:8].cuda())
    h=physical(p["h"][:8].cuda())
    args={k:p[k][:8].cuda() for k in ("mag","odd","u","unit")}
    records=[]
    for a in arms:
        engine=SignedIssue(out/f"{a}_42_{steps}.pt")
        z=engine.net(*model_inputs(args,slice(None),a))
        from_cache=h+physical(z)
        both=engine(x)
        b_delta=(both-from_cache).abs().max().item()
        current=[]
        for i in range(4):
            torch.cuda.synchronize()
            t=time.monotonic()
            alone=engine(x[:1].contiguous())
            torch.cuda.synchronize()
            if i:
                current.append(1000*(time.monotonic()-t))
        diff=(alone-from_cache[:1])
        e=(from_cache[:1]-y[:1]).square().mean()
        true_delta=float((((alone-y[:1]).square().mean()-e)/e).abs())
        delta_rms=float((diff.square().mean()/e).sqrt())
        assert engine.denoises==(0 if a.startswith("history") else 4)
        assert b_delta<1e-5 and true_delta<.005 and delta_rms<.005,(a,b_delta,true_delta,delta_rms)
        # Changes only concern a different sample in the readout batch.
        args2={k:v.clone() for k,v in args.items()}
        args2["odd"][1].add_(.3)
        assert torch.equal(z[:1],engine.net(*model_inputs(args2,slice(None),a))[:1])
        A=physical(p["y"][:2].cuda())
        alt=A.flip(2)
        assert not torch.equal(A,alt)
        assert torch.equal(z,engine.net(*model_inputs(args,slice(None),a)))
        records.append(dict(arm=a,step_budget=steps,denoises=engine.denoises,
          latency_median_ms=float(np.median(current)),batch_delta=b_delta,one_rms=diff.square().mean().sqrt().item(),
          relative_mse_delta=true_delta,observation_sha=digest(x[:1]),gpu=torch.cuda.get_device_name()))
    pd.DataFrame(records).to_csv(out/"issue_audit.csv",index=False)
    (out/"issue_audit.json").write_text(json.dumps(dict(unseen_Y_never_passed=True,independent_windows=True,
        caches_not_used_by_issue=True,shape=[1,2,20,32,64],arms=arms),indent=2)+"\n")
    np.save("/tmp/dipred-signed-transfer-observation.npy",x[0].cpu().numpy())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",default=["signed","history","free"])
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--out",type=Path,default=HERE/"neural")
    a=p.parse_args()
    run(a.out,a.arms,a.steps)
