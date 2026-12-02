"""Audit publication feedback, denoiser calls, matched signed interventions and deployed cost."""
import argparse
import gc
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from flow import fields, records
from .data import ROOT
from .single_forecast import Forecast
from .stacked_transport import Stacked


def prefix():
    row=dict(records("development")[0],start=0)
    return fields([row],0,20),[row]


@torch.inference_mode()
def verify():
    x,rows=prefix()
    ref=Forecast("corrected")
    model=Stacked("paired",trained=False)
    sampler=model.base.path.native.native
    results={}
    for seed in (None,137):
        log=dict(members_per_window=1,windows=0,denoiser_calls=0,feedback_max_gap=0.)
        expected=[x]
        def enter(net,args):
            log["denoiser_calls"]+=len(args[1])
            if int(args[1][0])==99:
                gap=(args[2]-(expected[0]-sampler.mean)/sampler.std).abs().max().item()
                log["feedback_max_gap"]=max(log["feedback_max_gap"],gap)
                log["windows"]+=1
        def publish(t,h,v,p):
            assert torch.equal(expected[0],h)
            if t==0:assert torch.equal(v,p)
            expected[0]=v
        hook=sampler.net.net.register_forward_pre_hook(enter)
        try:out=model.forecast(x,200,rows,seed,observe=publish)
        finally:hook.remove()
        off=model.forecast(x,200,rows,seed,action="off")
        base=ref(x,200,seed,rows)
        same=ref(x,200,seed,rows)
        log["frozen_base_repeat_max_gap"]=(same-base).abs().max().item()
        log["disabled_vs_frozen_base_max_gap"]=(off-base).abs().max().item()
        log["first_window_gap"]=(out[:,:,:20]-base[:,:,:20]).abs().max().item()
        # The inherited overlapping CUDA patch assembly can differ at float32
        # roundoff even across two unchanged runs. Within a single trajectory
        # we require exact feedback and exact equality to p on its first issue.
        tol=32*torch.finfo(x.dtype).eps*max(1.,float(base.abs().max()))
        log["separate_run_absolute_tolerance"]=tol
        if ((log["denoiser_calls"],log["windows"],log["feedback_max_gap"])!=(40,10,0)
            or max(log["frozen_base_repeat_max_gap"],log["disabled_vs_frozen_base_max_gap"],log["first_window_gap"])>tol):
            raise ValueError(log)
        results["zero" if seed is None else str(seed)]=log
    # Counterfactuals share h, b, p, and incoming estimated error. Only the
    # signed outgoing increment changes. The deployed sampler runs once here.
    model.begin(x,200)
    max_mean=max_energy=max_dot=0.
    for t in range(0,200,20):
        h=model.base.path.strong.h
        state=model.model.previous
        v,p,_,_=model.step(t)
        if t==0:continue
        b=model.base.path.native.field
        next_state=model.model.previous
        choices=[v]
        for action in ("minus","energy"):
            model.model.previous=state
            choices.append(model.model.release(t,h,b,p,model.w,action)[0])
        model.model.previous=next_state
        model.base.path.strong.h=v.contiguous()
        energies=[(q-q.mean(2,keepdim=True)).square().sum((2,3,4)) for q in choices]
        for q,e in zip(choices[1:],energies[1:]):
            max_mean=max(max_mean,(choices[0].mean(2)-q.mean(2)).abs().max().item())
            max_energy=max(max_energy,((e-energies[0]).abs()/energies[0].clamp_min(1e-15)).max().item())
        delta=v-p
        ac=p-p.mean(2,keepdim=True)
        den=(delta.square().sum((2,3,4))*ac.square().sum((2,3,4))).clamp_min(1e-24).sqrt()
        max_dot=max(max_dot,((delta*ac).sum((2,3,4)).abs()/den).max().item())
    if max_mean>5e-7 or max_energy>1e-4:raise ValueError((max_mean,max_energy))
    results["common_history_interventions"]=dict(max_spatial_mean_gap=max_mean,max_relative_fluctuation_energy_gap=max_energy,
                                                max_abs_increment_to_strong_fluctuation_cosine=max_dot)
    (ROOT/"results/probability_feedback_audit.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


@torch.inference_mode()
def cost():
    x,rows=prefix()
    result=[]
    from .phase_increment_state import PhaseForecast
    for method in ("calibrated","probability_transport","source_error_transport","phase_increment"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        assets={}
        raw_load=torch.load
        def load(path,*args,**kwargs):
            loc=Path(path)
            assets[str(loc.resolve())]=loc.stat().st_size
            return raw_load(path,*args,**kwargs)
        with patch.object(torch,"load",load):
            model=(Forecast("corrected") if method=="calibrated" else PhaseForecast() if method=="phase_increment"
                   else Stacked("paired" if method=="probability_transport" else "empirical",trained=False))
        load_bytes=torch.cuda.memory_allocated()-before
        def issue(h):
            return model(x,h,keys=rows) if method=="calibrated" else model.forecast(x,h,rows)
        for h in (200,840):
            issue(h)
            torch.cuda.synchronize()
            ready=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ms=[]
            for _ in range(11):
                start=time.perf_counter()
                y=issue(h)
                torch.cuda.synchronize()
                ms.append(1000*(time.perf_counter()-start))
                del y
            result.append(dict(method=method,horizon=h,batch=1,repeats=len(ms),median_ms=np.median(ms),p90_ms=np.quantile(ms,.9),
                               resident_bytes=load_bytes,workspace_peak_bytes=torch.cuda.max_memory_allocated()-ready,
                               learned_asset_bytes=sum(assets.values()),per_sample_denoiser_calls=4*h//20,gpu=torch.cuda.get_device_name()))
        del model
    pd.DataFrame(result).to_csv(ROOT/"results/cost/probability_transport.csv",index=False)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("verify","cost"))
    a=p.parse_args()
    if a.task=="verify":verify()
    else:cost()
