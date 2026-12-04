"""Synchronized, batch-one timings on actual validation streams."""
import time
import numpy as np
import pandas as pd
import torch
from .predict import Session
from research.structured_residual.core import Native
from .common import *


def measure(fn):
    sync();start=time.perf_counter();result=fn();sync()
    return result,(time.perf_counter()-start)*1000


def run():
    lock=read_json(OUT/'freeze.json')
    (h,b,y),ids,prev,t=stream('selection');rows=[]
    for arm in ['C0']+lock['arms']+(['map'] if (OUT/'map-freeze.json').exists() else []):
        for adapt in ([False,True] if lock['allow_A1'] and arm in ('none','always','GF','latent','single','two','four') else [False]):
            s=Session(arm,42,adapt);p=[];r=[];peak=[]
            for i,case in enumerate(ids):
                if not case[2]:s.reset()
                initial=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                z,pt=measure(lambda:s.issue(h[i:i+1],b[i:i+1],float(t[i])))
                _,ut=measure(lambda:s.reveal(y[i:i+1]))
                if case[2] and i>=4:
                    p.append(pt);r.append(ut);peak.append(torch.cuda.max_memory_allocated()-initial)
            rows.append(dict(arm=arm,adapt=adapt,seed=42,batch=1,warm_post_issues=len(p),head_ms=np.median(p),
                             reveal_ms=np.median(r),extra_peak_bytes=max(peak),C0_allocated=sum(v.numel() for v in s.c0.parameters()),
                             trainable=sum(v.numel() for v in s.net.parameters()) if s.net else 0,device=torch.cuda.get_device_name()))
    native=Native(device=DEVICE)
    def roll():
        x=h[:1]
        for _ in range(N):x=native(x)
        return x
    roll()
    raw=np.median([measure(roll)[1] for _ in range(7)])
    pd.DataFrame(rows).assign(raw_10_blocks_ms=raw,native_calls=10).to_csv(OUT/'cost.csv',index=False)


if __name__=='__main__':setup();run()
