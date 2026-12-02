"""Interleave paired H200 timing for the frozen formal arms on the same device and input."""
import numpy as np
import pandas as pd
import torch
from flow import Native

from .data import ROOT,Episodes
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue


@torch.inference_mode()
def main():
    native=Native()
    ds=Episodes("dipred","dev")
    x=ds.load(ds.cases(200,"dev")[:1],20)[:,:,:20].contiguous()
    arms=("no_corrector","long_simple","long_pool_fixed","long_pool_fixed_mean","long_pool_shared")
    nets={arm:load(arm,42,native)[0] for arm in arms}
    rows=[]
    def run(arm):
        h=x
        for _ in range(10):
            h,_=issue(nets[arm],native,h,"no_corrector" if arm=="no_corrector" else "simple")
        return h
    for arm in arms:
        for _ in range(3):run(arm)
    for repeat in range(15):
        for arm in (*arms[repeat%len(arms):],*arms[:repeat%len(arms)]):
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();v=run(arm);end.record();end.synchronize()
            peak=torch.cuda.max_memory_allocated()
            rows.append(dict(arm=arm,repeat=repeat,h200_ms=start.elapsed_time(end),
                        extra_peak_bytes=peak-before,process_peak_bytes=peak,params=0 if nets[arm] is None else sum(t.numel() for t in nets[arm].parameters())))
            del v
    data=pd.DataFrame(rows)
    data.to_csv(ROOT/"results"/"simple_res_pool_runtime.csv",index=False)
    print(data.groupby("arm")[["h200_ms","extra_peak_bytes","params"]].median().to_string())


if __name__=="__main__":
    main()
