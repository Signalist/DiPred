"""Synchronized one-trajectory latency, native calls and source data budgets."""
import time
import pandas as pd
import torch
from .data import OUT,Native,panel,simple
from .evaluation import Forecast
from .episode import Episode
from .screen import MODELS


@torch.inference_mode()
def main():
    h=panel("validation")[0][:1].contiguous()
    native=Native();rows=[]
    names=("raw","simple","conv40","spectral","conditioned","orderless","tile16_phase",
           "hind_defect","neural-state","neural-local","episode_current","episode_plain")
    for name in names:
        long=name.startswith("episode_")
        net=Episode(name,"unobserved",42,native) if long else Forecast(name,42,native)
        def issue():
            x=h
            if long: net.reset(h)
            for _ in range(9 if long else 1):
                x,_=net.issue(x)
            return x
        for _ in range(2): issue()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        init=torch.cuda.memory_allocated()
        ms=[];calls=native.calls
        for _ in range(20):
            t=time.perf_counter();issue();torch.cuda.synchronize()
            ms.append((time.perf_counter()-t)*1000)
        import numpy as np
        rows.append(dict(method=name,forecast_frames=180 if long else 20,
                         calls_per_issue=(native.calls-calls)/20,median_ms=np.median(ms),p90_ms=np.quantile(ms,.9),
                         allocated_before_mb=init/2**20,temporary_peak_mb=(torch.cuda.max_memory_allocated()-init)/2**20))
    pd.DataFrame(rows).to_csv(OUT/"inference-cost.csv",index=False)


if __name__=="__main__": main()
