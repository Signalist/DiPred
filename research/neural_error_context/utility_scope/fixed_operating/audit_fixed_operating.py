"""Check original measured single-issue and exact no-native history replay."""
import time

import numpy as np
import pandas as pd
import torch

from operating_data import HERE,bundle,stream
from issue_fixed_operating import FixedOperatingIssue
from state_data import digest

@torch.inference_mode()
def main():
    p=bundle("source_selection")
    raw,rows=next(iter(stream("source_selection")))
    x,z,y=[v[:1].cuda() for v in p["data"]]
    b=raw["b"][:1].cuda()
    assert torch.equal(x.cpu(),raw["x"][:1]) and rows[0]==p["rows"][0]
    results=[]
    for arm in ("unsigned","history"):
        net=FixedOperatingIssue(arm)
        cache=net.from_fields(x,z,b)
        if arm=="history":
            a=net.from_fields(x,z,b+1)
            assert torch.equal(cache,a)
        runtime=[]
        for _ in range(4):
            torch.cuda.synchronize()
            t0=time.perf_counter()
            pred=net(x)
            torch.cuda.synchronize()
            runtime.append(1000*(time.perf_counter()-t0))
        error=(cache-pred).abs().max().item()
        assert error<3e-5,(arm,error)
        assert net.calls==(0 if arm=="history" else 4)
        results.append(dict(arm=arm,denoises=net.calls,issue_ms=np.median(runtime),
                            cache_max=float((cache-pred).abs().max()),input_sha=digest(x),
                            device=torch.cuda.get_device_name()))
    pd.DataFrame(results).to_csv(HERE/"issue_audit.csv",index=False)

if __name__=="__main__":
    main()
