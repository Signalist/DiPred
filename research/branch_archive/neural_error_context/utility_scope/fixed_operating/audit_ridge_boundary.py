"""Use a real source trajectory to independently issue and compare the diagnostic."""
import time

import numpy as np
import pandas as pd
import torch

from operating_data import bundle,stream
from ridge_boundary import ROOT
from issue_ridge_boundary import RidgeIssue
from state_data import digest

@torch.inference_mode()
def main():
    packet=bundle("source_selection")
    raw,_=next(iter(stream("source_selection")))
    x,z,y=[v[:1].cuda() for v in packet["data"]]
    b=raw["b"][:1].cuda()
    assert torch.equal(x.cpu(),raw["x"][:1])
    net=RidgeIssue()
    fit=net.from_fields(x,z,b)
    times=[]
    for _ in range(4):
        torch.cuda.synchronize()
        start=time.perf_counter()
        pred=net(x)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    error=(fit-pred).abs().max().item()
    assert error<3e-5 and net.calls==4
    signed=pd.read_csv(ROOT/"physical_leads.csv.gz",low_memory=False)
    row=packet["rows"][0]
    scored=signed.loc[signed.role.eq("source_selection")&signed.arm.eq("split_signed")&signed.file.eq(row["file"])&signed.origin.eq(row["origin"])].sort_values("lead")
    risk=(fit-y).square().mean((1,3,4))[0].cpu().numpy()
    assert len(scored)==20 and np.allclose(risk,scored.mse,atol=1e-8,rtol=3e-5)
    pd.DataFrame([dict(arm="split_signed",denoises=net.calls,issue_ms=np.median(times),cache_max=error,
                       input_sha=digest(x),device=torch.cuda.get_device_name())]).to_csv(ROOT/"issue_audit.csv",index=False)

if __name__=="__main__":
    main()
