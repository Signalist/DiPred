"""Count original denoiser calls, compare published histories and time the complete path."""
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


@torch.inference_mode()
def run():
    r=dict(records("development")[0],start=0)
    x=fields([r],0,20)
    results,checks,assets=[],{},{}
    for arm in ("native","flat","strong","corrected","unordered","initial_only","previous_plus","initial_mean","prior"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before=torch.cuda.memory_allocated()
        used={}
        loader=torch.load
        def trace(path,*a,**kw):
            if isinstance(path,(str,Path)):
                loc=Path(path).resolve()
                used[str(loc.relative_to(ROOT.parent)) if ROOT.parent in loc.parents else loc.name]=loc.stat().st_size
            return loader(path,*a,**kw)
        start=time.perf_counter()
        with patch.object(torch,"load",trace):
            model=Forecast(arm)
        torch.cuda.synchronize()
        startup=time.perf_counter()-start
        assets[arm]=used
        resident=torch.cuda.memory_allocated()-before
        native=None if model.sampler is None else model.sampler.native
        state=dict(t=0,expected=x,calls=0,batch_calls=0,gap=0.,windows=0)
        def incoming(net,args):
            labels=args[1]
            state["calls"]+=len(labels)
            state["batch_calls"]+=1
            if int(labels[0])==99:
                state["windows"]+=1
                h=(state["expected"]-native.mean)/native.std
                state["gap"]=max(state["gap"],(args[2]-h).abs().max().item())
        def published(t,h,v):
            assert t==state["t"] and torch.equal(h,state["expected"])
            state["expected"]=v
            state["t"]+=20
        handle=native.net.net.register_forward_pre_hook(incoming) if native is not None else None
        try:
            prediction=model(x,200,observe=published)
        finally:
            if handle is not None:
                handle.remove()
        independent=arm in ("initial_mean","prior")
        calls=0 if independent else 40
        assert state["calls"]==calls and state["windows"]==calls//4 and state["gap"]==0 and state["t"]==(0 if independent else 200)
        checks[arm]={k:v for k,v in state.items() if k!="expected"}
        assert prediction.shape==(1,2,200,32,64)
        del state["expected"],prediction
        for h in (200,840):
            model(x,h)
            torch.cuda.synchronize()
            ready=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            elapsed=[]
            for _ in range(9):
                tic=time.perf_counter()
                out=model(x,h)
                torch.cuda.synchronize()
                elapsed.append(1000*(time.perf_counter()-tic))
                del out
            results.append(dict(arm=arm,horizon=h,batch=1,repeats=9,median_ms=float(np.median(elapsed)),
                                p90_ms=float(np.quantile(elapsed,.9)),startup_s=startup,total_asset_bytes=sum(used.values()),
                                loaded_bytes=resident,workspace_peak_bytes=torch.cuda.max_memory_allocated()-ready,
                                denoiser_calls=0 if independent else 4*h//20,gpu=torch.cuda.get_device_name()))
        del state,handle,model,native
        print("timed",arm,flush=True)
    pd.DataFrame(results).to_csv(ROOT/"results/cost/single_diffusion.csv",index=False)
    (ROOT/"results/cost/single_diffusion_assets.json").write_text(json.dumps(assets,indent=2)+"\n")
    (ROOT/"results/single_feedback_checks.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__=="__main__":
    run()
