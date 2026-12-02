"""Audit the direct sign filter's feedback, temporal basis, and actual denoiser count."""
import argparse
import json
import time

import numpy as np
import torch

from .data import Episodes, ROOT
from .inflow_observability import Observer
from .residual_sign_state import Forecast, issue, temporal
from wake_audit.evaluate import configure


@torch.inference_mode()
def audit(seed):
    ds=Episodes("dipred","dev")
    rows=ds.cases(200,"dev")[:2]
    x=ds.load(rows,200)[:,:,:20].contiguous()
    model=Forecast("ordered",seed)
    basis,_=temporal("cuda")
    gram=basis.double()@basis.double().T
    result={"temporal_basis_max_error":float((gram-torch.eye(19,device="cuda")).abs().max())}
    for noise in (None,873):
        model.begin(x,200)
        expected=x
        delta_max=0.
        counted=[]
        labels=[]
        def count(net,args,output):
            counted.append(len(args[0]))
            labels.append(int(args[1][0]))
        hook=model.m.gain.path.native.native.net.net.register_forward_hook(count)
        try:
            for t in range(0,200,20):
                assert torch.equal(model.m.gain.path.strong.h,expected)
                v,p,_=model.step(t,rows,noise)
                if not t:
                    assert torch.equal(v,p)
                delta_max=max(delta_max,float((v-p).mean(2).abs().max()))
                expected=v
            calls=sum(counted)//len(x)
            if calls!=40 or labels!=[99,66,33,0]*(10 if noise is None else 10*len(x)):
                raise ValueError((calls,labels))
        finally:
            hook.remove()
        result["zero" if noise is None else str(noise)]=dict(calls_per_release_h200=calls,
                feedback_windows=10,first_window_equal=True,max_increment_time_mean=delta_max)
    print(result,flush=True)
    (ROOT/"results/residual_sign_invariants.json").write_text(json.dumps(result,indent=2)+"\n")


@torch.inference_mode()
def cost(seed):
    ds=Episodes("dipred","dev")
    x=ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    rows=ds.cases(200,"dev")[:1]
    out=[]
    for mode in ("base","ordered"):
        m=Observer() if mode=="base" else Forecast("ordered",seed)
        def run():
            if mode=="base":
                m.gain.begin(x,200,"ordered")
                for t in range(0,200,20):
                    issue(m,t,None)
            else:
                m.begin(x,200)
                for t in range(0,200,20):
                    m.step(t,rows,None)
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(15):
            tic=time.perf_counter()
            run()
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-tic))
        params=0 if mode=="base" else sum(v.numel() for v in m.net.parameters())+m.w.numel()
        out.append(dict(arm=mode,median_ms=float(np.median(times)),p90_ms=float(np.quantile(times,.9)),
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,learned_coefficients=params,
                        parameter_bytes=4*params,denoiser_calls=40))
        del m
    (ROOT/"results/residual_sign_cost.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("audit","cost"))
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    configure("cuda")
    (audit if args.task=="audit" else cost)(args.seed)
