"""Batch-one synchronized inference including each policy's initialization, on one source training prefix."""
import json
import statistics
import time
import numpy as np
import torch
from reliability.backbone import configure
from .evaluate import System
from .io_data import CACHE, RESULTS


@torch.no_grad()
def run():
    configure()
    x=torch.from_numpy(np.load(CACHE/'train-naca.npy',mmap_mode='r')[0,0,:,:20].copy())[None].cuda()
    result=[]
    for name in ('fno_naca','fno_cylinder','legacy_fno','legacy_dipred'):
        system=System(name,42)
        for arm in ('native','center','plus'):
            times=[]
            for repeat in range(6):
                torch.cuda.synchronize()
                begin=time.perf_counter()
                if arm=='native':
                    h=x
                    for _ in range(10):
                        h=system.model(h)
                else:
                    system.initialize(x,True,200)
                    h=x
                    for t in range(0,200,20):
                        b=system.model(h)
                        h=system.issue(b,h,t,arm)
                torch.cuda.synchronize()
                if repeat:
                    times.append(1000*(time.perf_counter()-begin))
            result.append(dict(system=name,arm=arm,median_ms=statistics.median(times),times_ms=times))
    (RESULTS/'timing.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),seed=42,
        batch=1,horizon=200,measurements=result),indent=2)+'\n')


if __name__=='__main__':
    run()
