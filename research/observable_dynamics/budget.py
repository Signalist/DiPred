"""Synchronized trajectory timing with real calibration inputs and explicit parameter accounting."""
import time
import numpy as np
import pandas as pd
import torch
from research.temporal_residual.evaluation import origins,load_block
from research.temporal_residual.screen import MODELS
from research.temporal_residual.data import simple
from .common import OUT,WEIGHTS,Native
from .score import net_for,issue,BASE


def dim(t): return t.numel()*(2 if t.is_complex() else 1)


def parameters(name,simple_params):
    if name=="raw": return 0,0
    if name=="simple": return simple_params,simple_params
    tile=dim(torch.load(MODELS/"tile16_phase-42.pt",map_location="cpu")["w"])
    if name.startswith("episode_"):
        kind=name.split("_",1)[1]
        p="unobserved" if kind=="plain" else "lttta"
        extra=sum(dim(w) for w in torch.load(MODELS/f"episode-{p}-{kind}-42.pt",map_location="cpu"))
        conditioned=0 if kind=="plain" else dim(torch.load(MODELS/"conditioned-42.pt",map_location="cpu")["w"])
        return extra,simple_params+conditioned+extra
    if name=="tile16_phase":return tile,simple_params+tile
    ck=torch.load(WEIGHTS/f"{name}-42.pt",map_location="cpu")
    if name.startswith("age-"):
        extra=dim(ck["w"])+(16 if name!="age-cosine" else 0)
    else: extra=dim(ck["w"] if isinstance(ck,dict) else ck)
    base=simple_params+(tile if name.startswith(("spectral-","diffusion-","age-")) else 0)
    return extra,extra+base


@torch.inference_mode()
def main():
    native=Native();meta=origins("calibration")[:1]
    source=[load_block(meta,j) for j in range(10)]
    simple_params=sum(p.numel() for p in simple(42)[0].parameters())
    rows=[]
    for task in BASE:
        for name in ["raw","simple",BASE[task],"transport-mixed","spectral-shared","age-learned"]+(["diffusion-tape"] if task=="short" else []):
            net=net_for(name,task,42,native)
            def run():
                h=source[0]
                if hasattr(net,"reset"): net.reset(h)
                for j in range(1 if task=="short" else 9):
                    p,_=issue(net,task,h)
                    if task=="lttta" and hasattr(net,"reveal"): net.reveal(source[j+1])
                    h=source[j+1] if task=="lttta" else p
            run();run();torch.cuda.synchronize()
            ms=[];calls=native.calls
            for _ in range(12):
                t=time.perf_counter();run();torch.cuda.synchronize();ms.append((time.perf_counter()-t)*1000)
            extra,total=parameters(name,simple_params)
            rows.append(dict(task=task,method=name,extra_params=extra,total_corrector_params=total,
                 backbone_params=sum(p.numel() for p in native.parameters()),calls=(native.calls-calls)/12,
                 median_ms=np.median(ms),p90_ms=np.quantile(ms,.9),gpu=torch.cuda.get_device_name()))
    pd.DataFrame(rows).to_csv(OUT/"latency.csv",index=False)


if __name__=="__main__":main()
