"""Synchronized wall time from 20 observed fields to 200 issued frames; no target loading."""
import statistics
import time
import pandas as pd
import torch
from flow import Native, cases, fields
from spatial_subspace.common import Background
from .core import OUT
from .score import create, release


@torch.no_grad()
def run():
    native,bg=Native(),Background()
    x=fields(cases('development',[400],200)[:1],0,20)
    names=['native','analogsplit','A','distill','frame','frame_norm','direction_plus','direction_shared',
           'prop_parity','ar_rebased']
    policies={k:create(k,42,bg) for k in names}
    times={k:[] for k in names}
    for rep in range(6):
        for k in names[rep:]+names[:rep]:
            torch.cuda.synchronize();start=time.perf_counter()
            if k=='native':
                h=x
                for _ in range(10):h=native(h)
            else:
                mu=bg.memory(x)
                for h in release(native,bg,policies[k],x,mu,200):pass
            torch.cuda.synchronize()
            if rep:times[k].append(1000*(time.perf_counter()-start))
    pd.DataFrame([dict(method=k,median_ms=statistics.median(v),min_ms=min(v),max_ms=max(v),repetitions=len(v),
                       batch=1,horizon=200,device=torch.cuda.get_device_name()) for k,v in times.items()]).to_csv(OUT/'cost.csv',index=False)


if __name__=='__main__':run()
