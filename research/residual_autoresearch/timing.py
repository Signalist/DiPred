"""Batch-one physical end-to-end latency on a registered source trajectory."""
import time
import numpy as np
import pandas as pd
import torch
from research.observable_dynamics.budget import parameters
from research.observable_dynamics.score import measures,net_for,issue
from research.temporal_residual.data import simple
from research.temporal_residual.evaluation import origins,load_block
from .deploy import Predictor
from .lock import verify
from .record import OUT,experiment
from .window import DifferentiableNative


@torch.inference_mode()
def main():
    lock=verify();ids=origins("calibration")[:1]
    truths=[load_block(ids,j) for j in range(10)]
    simple_params=sum(v.numel() for v in simple(42)[0].parameters())
    rows=[]
    for task,family in lock["selected"].items():
        kind,steps=family.split(":");ref=lock["config"]["foundation"][task]
        for candidate in (False,True):
            name=kind+"-"+steps if candidate else ref
            with experiment(f"TIME-{task}-{name}","AUD-source","End-to-end legal latency, batch one",dict(seed=271,simple_seed=42,repeats=9,warmup=2)) as cost:
                if candidate:
                    stream=Predictor(kind,271,int(steps),task);native=stream.native
                    def forecast():
                        stream.reset(truths[0])
                        for j in range(1 if task=="short" else 9):
                            stream.issue()
                            if task=="lttta":stream.score_and_reveal(truths[j+1])
                    extra=sum(v.numel() for v in stream.head.parameters())
                    total=parameters("simple" if stream.state else ref,simple_params)[1]+extra
                else:
                    native=DifferentiableNative();net=net_for(ref,task,42,native)
                    def forecast():
                        h=truths[0]
                        if hasattr(net,"reset"):net.reset(h)
                        for j in range(1 if task=="short" else 9):
                            p,_=issue(net,task,h)
                            if task=="lttta":
                                h=truths[j+1];measures(p,h)
                                if hasattr(net,"reveal"):net.reveal(h)
                            else:h=p
                    extra,total=parameters(ref,simple_params)
                forecast();forecast();torch.cuda.synchronize();start=native.calls
                ms=[]
                for _ in range(9):
                    tic=time.perf_counter();forecast();torch.cuda.synchronize()
                    ms.append(1000*(time.perf_counter()-tic))
                rows.append(dict(task=task,method=name,ms_median=np.median(ms),ms_p90=np.quantile(ms,.9),
                    calls=(native.calls-start)/9,head_params=extra,total_corrector_params=total,
                    native_params=sum(v.numel() for v in native.parameters()),gpu=torch.cuda.get_device_name()))
                cost.update(calls=native.calls,result="timing.csv")
    pd.DataFrame(rows).to_csv(OUT/"timing.csv",index=False)


if __name__=="__main__":main()
