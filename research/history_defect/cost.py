import time
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.dy_state.common import dataset
from research.residual_mechanism.train import sync
from research.residual_mechanism.predict import predict
from .score import network,BASELINES
from .train import OUT,PRIOR,CFG,DEVICE,setup,read_json


@torch.inference_mode()
def main():
    h,b,_=dataset("cross","selection")[0]
    h,b=h[:2].to(DEVICE),b[:2].to(DEVICE)
    native=Native(device=DEVICE)
    nets={k:network("cross",42,k) for k in ("Response-physical","Filter-physical","SimpleRes-physical","Wide-physical")}
    torch.testing.assert_close(native(h),b,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(predict(h,native,nets["Response-physical"]),b+nets["Response-physical"](h,b),atol=2e-6,rtol=1e-5)
    rows=[]
    for name,net in {"Native":native,**nets}.items():
        args=(h,) if name=="Native" else (h,b)
        for _ in range(5):
            net(*args)
        sync()
        times=[]
        for _ in range(25):
            t=time.perf_counter();net(*args);sync()
            times.append((time.perf_counter()-t)*1000/len(h))
        rows.append(dict(arm=name,batch=len(h),device=torch.cuda.get_device_name(),repeats=len(times),
                         p10_ms=np.quantile(times,.1),median_ms=np.median(times),p90_ms=np.quantile(times,.9)))
    pd.DataFrame(rows).to_csv(OUT/"latency.csv",index=False)
    rows=[]
    for proto in ("cross","same"):
        for seed in CFG["seeds"]:
            for folder,arms in ((OUT,CFG["arms"]),(PRIOR,BASELINES)):
                r=read_json(folder/proto/str(seed)/"training.json")
                for arm in arms:
                    v=r["methods"][arm]
                    rows.append(dict(protocol=proto,seed=seed,arm=arm,shared_prep_seconds=r.get("features_seconds",0),
                                     **{k:v[k] for k in ("parameters","windows","steps","seconds","selected")}))
    pd.DataFrame(rows).to_csv(OUT/"training-cost.csv",index=False)


if __name__=="__main__":
    setup()
    main()
