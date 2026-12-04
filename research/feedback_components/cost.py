"""Measure shared and exclusive inference on legal single-issue validation inputs."""
import time
import numpy as np
import pandas as pd
import torch
from .common import *
from .train import Panel,restore
from .model import correction,pooled
from research.structured_residual.core import Native


def measure(action,n):
    for _ in range(3):action()
    ms=[];mem=[]
    for _ in range(n):
        w.sync();torch.cuda.reset_peak_memory_stats();allocated=torch.cuda.memory_allocated();tic=time.perf_counter()
        out=action();w.sync();ms.append(1000*(time.perf_counter()-tic))
        mem.append(torch.cuda.max_memory_allocated()-allocated);del out
    return np.median(ms),int(np.median(mem))


@torch.no_grad()
def run():
    p=Panel('selection');seed=42;i=3;args=p.subset(slice(i,i+1));history=p.bank(torch.tensor([i],device=w.DEVICE))
    h,b,mb,mr,v,t=args;c0=w.old_model('direct0',seed);refnet=chosen('map',seed)
    base=b+w.old_delta(c0,h,b)
    def reference():return base+predict_increment(refnet,*args)
    def native():
        seq=[];ctx=h
        for _ in range(10):ctx=backbone(ctx);seq.append(ctx)
        return torch.stack(seq,1)
    backbone=Native(device=w.DEVICE)
    costs=[]
    def add(name,fn,n=60):
        ms,peak=measure(fn,n);costs.append(dict(operation=name,median_ms=ms,peak_increment_bytes=peak,reps=n))
    add('P20x10',native,12);add('C0 given B',lambda:b+w.old_delta(c0,h,b))
    add('map given C0',reference)
    lock=w.read_json(OUT/'A0-freeze.json');ref=reference()
    for a in lock['arms']:
        net=restore(a,seed)
        if a=='pool':add(a+' given C0',lambda:base+pooled(net,refnet,args,history)[0])
        else:add(a+' increment',lambda:correction(net,args))
    pd.DataFrame(costs).to_csv(OUT/'latency.csv',index=False)


if __name__=='__main__':w.setup();run()
