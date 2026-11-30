"""End-to-end latency for one physical trajectory including establishment of the prefix memory."""
import json
import time
import numpy as np
import torch
from .data import OUT,array,dataset,save
from .evaluate import Forecast
from .seal import verify
from .adapt import Plan,tensors

@torch.no_grad()
def main():
    cfg=verify();winner=cfg['selected'];x=array(dataset('dev')[:1],'x');res=[]
    for model in ('fno','dipred'):
        nat=Forecast(model,42,['native'])
        gain=nat.speed/x.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt() if model=='dipred' else 1.
        for arm in ('native','adapt_alone',winner):
            sys=Forecast(model,42,[winner],winner) if arm==winner else None
            obj=tensors() if arm=='adapt_alone' else None
            for horizon in (200,1200):
                durations=[]
                for j in range(9):
                    torch.cuda.synchronize();st=time.perf_counter()
                    if arm=='native':
                        h=x*gain
                        for _ in range(horizon//20):
                            h=nat.native(h.contiguous());(h/gain).cpu()
                    elif arm=='adapt_alone':
                        p=Plan(x,obj,horizon,kinds=['ordered']);p.paths['ordered'].cpu()
                    else:sys.rollout(x,horizon)
                    torch.cuda.synchronize();durations.append(1000*(time.perf_counter()-st))
                res.append(dict(model=model,arm=arm,horizon=horizon,median_ms=float(np.median(durations[2:])),measurements_ms=durations[2:]))
    save(OUT/'cost.json',dict(device=torch.cuda.get_device_name(),batch=1,seed=42,warmups=2,retained=7,rows=res))
if __name__=='__main__':main()
