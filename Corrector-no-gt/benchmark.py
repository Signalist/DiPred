"""Warm, synchronized A100 latency, including all initialization-time trajectory features."""
import random
import statistics
import time
import torch
from flow import RESULTS,Native,blocks,cases,fields,table
from score import load


def run():
    native=Native()
    specs=[('native',20),('oldG',20),('nnfree',20),('analogdiagonal',20),('analogsplit',20),
           ('analogsplit',10),('analogsplit',5),('bridgeon',20),('bridgeperm',20)]
    actions={key:load(*key,42) for key in specs}
    rows=[]
    for bs in [1,6]:
        init=fields(cases('development',[400],400)[:bs],0,20)
        for horizon in [200,400]:
            jobs=specs*6
            random.Random(214).shuffle(jobs)
            timings={k:[] for k in specs}
            for key in jobs:
                arm,stride=key
                action=actions[key]
                torch.cuda.synchronize()
                start=time.perf_counter()
                pred=torch.cat([q for _,_,_,q in blocks(native,init,horizon,stride,action)],2)
                torch.cuda.synchronize()
                timings[key].append(time.perf_counter()-start)
            for (arm,stride),values in timings.items():
                val=values[1:]
                rows.append(dict(arm=arm,stride=stride,horizon=horizon,batch=bs,repeats=len(val),
                     net_calls_per_path=4*horizon//stride,median_ms_per_batch=1000*statistics.median(val),
                     min_ms_per_batch=1000*min(val),ms_per_path=1000*statistics.median(val)/bs))
    table(RESULTS/'latency.csv',rows)


if __name__=='__main__':
    with torch.no_grad():run()
