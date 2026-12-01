"""Synchronized end-to-end inference timing including source retrieval and all native calls."""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from .data import Episodes,ROOT
from .compare_paths import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def run(d,arms,H,seed,b,cb):
    data=Episodes(d,'dev')
    rows={r['re']:dict(r,start=0) for r in data.rows}
    samples=[data.load([r],0) for r in rows.values()]
    results=[]
    for name in arms:
        torch.cuda.synchronize();t=time.perf_counter()
        forecast=Forecast(d,name,seed,b,cb)
        torch.cuda.synchronize();load_time=time.perf_counter()-t
        for x in samples:forecast(x,H)
        torch.cuda.synchronize()
        baseline=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for k in range(5):
            for x in samples:
                torch.cuda.synchronize();start=time.perf_counter()
                output=forecast(x,H)
                torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
                assert output.shape[2]==H
                del output
        results.append(dict(domain=d,arm=name,H=H,fit_seed=seed,backbone=b,batch=1,repeats=len(times),
                            constructor_seconds=load_time,p50_ms=np.median(times),p90_ms=np.quantile(times,.9),
                            baseline_device_bytes=baseline,incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline,
                            gpu=torch.cuda.get_device_name(0),torch=torch.__version__))
        print(name,H,round(np.median(times),2),flush=True)
    folder=ROOT/'results/cost';folder.mkdir(exist_ok=True)
    dest=folder/f'{d}_{H}_s{seed}_b{b}.csv';df=pd.DataFrame(results)
    if dest.exists():
        old=pd.read_csv(dest);df=pd.concat([old[~old.arm.isin(arms)],df],ignore_index=True)
    df.to_csv(dest,index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--horizon',type=int,default=200);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--backbone',type=int,default=42);p.add_argument('--calibration-backbone',type=int)
    a=p.parse_args();configure('cuda');run(a.domain,a.arms,a.horizon,a.seed,a.backbone,a.calibration_backbone)
