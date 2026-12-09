"""Synchronized deployment timing of the reference and locked candidate, including C scoring."""
import time
import numpy as np
import pandas as pd
import torch
from research.observable_dynamics.budget import parameters
from research.temporal_residual.data import simple
from research.temporal_residual.evaluation import load_block,origins
from .common import OUT,job,ck_name
from .deploy import Predictor
from .lock import verify,REF
from .regional import Regional


@torch.inference_mode()
def main():
    loc=origins("calibration")[:1];ys=[load_block(loc,j) for j in range(10)]
    simple_size=sum(p.numel() for p in simple(42)[0].parameters());rows=[]
    for task,method in verify()["selected"].items():
        family,k=method.split("-")
        for name in ("REF",ck_name(family,k,337,32)):
            with job("TIME-"+task+"-"+name,"lock","timing",dict(batch=1,repeats=7,warmup=2,seed=337,simple=42),81) as cost:
                net=Predictor(task,name,337)
                def issue_episode():
                    net.reset(ys[0])
                    for j in range(1 if task=="short" else 9):
                        net.issue()
                        if task=="lttta":net.score_and_reveal(ys[j+1])
                issue_episode();issue_episode();torch.cuda.synchronize();ms=[]
                for _ in range(7):
                    tic=time.perf_counter();issue_episode();torch.cuda.synchronize()
                    ms.append(1000*(time.perf_counter()-tic))
                inc=sum(v.numel() for v in net.head.parameters()) if net.head is not None else 0
                if isinstance(net.head,Regional):inc+=(1 if k=="RTIED" else 16)*(110 if k=="RLOW" or (k=="RSHRINK" and not net.head.w[:,:120].reshape(16,30,4,40)[:,:,1:].any()) else 200)*40
                old=parameters(REF[task],simple_size)[1]
                rows.append(dict(task=task,method=name,p50_ms=np.median(ms),p90_ms=np.quantile(ms,.9),
                    times_ms=" ".join(f"{v:.4f}" for v in ms),calls_per_episode=net.native.calls/9,
                    simple_parameters=simple_size,inherited_corrector_parameters=old,new_coefficients=inc,
                    total_corrector=old+inc,backbone=sum(v.numel() for v in net.native.parameters()),gpu=torch.cuda.get_device_name()))
                cost.update(calls=net.native.calls,result="timing.csv")
            pd.DataFrame(rows).to_csv(OUT/"timing.csv",index=False)
if __name__=="__main__":main()
