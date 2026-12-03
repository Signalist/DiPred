"""Time the shared backbone and standalone correctors on the same GPU."""
import time
import numpy as np
import pandas as pd
import torch
from research.structured_residual.core import Native
from research.dy_state.common import dataset
from .train import DEVICE,OUT,model,setup,sync
from .frame import FrameCorrector
from .geometry import feature,field


@torch.no_grad()
def main():
    h,b,_=dataset("cross","selection")[0]
    h,b=h[:2].to(DEVICE),b[:2].to(DEVICE)
    native=Native(device=DEVICE)
    funcs=[("backbone-20",lambda: native(h),sum(p.numel() for p in native.parameters()))]
    for name in ("SimpleRes","Wide","Tangent","Shifted"):
        net=model(name).eval()
        net.load_state_dict(torch.load(OUT/"cross/42"/(name+"-physical.pt"),map_location=DEVICE))
        funcs.append((name,lambda net=net: net(h,b),sum(p.numel() for p in net.parameters())))
    for name in ("Motion","LeadOnly"):
        w=torch.load(OUT/"cross"/(name+"-physical.pt"),map_location=DEVICE)
        def run(weights=w):
            f,_=feature(h.double(),b.double())
            return field(f[...,:len(weights)]@weights,b.double())
        funcs.append((name,run,w.numel()))
    for name in ("FrameDirect","FrameTangent"):
        net=FrameCorrector(name,native.mean,native.std).to(DEVICE)
        net.load_state_dict(torch.load(OUT/"frame/42"/(name+".pt"),map_location=DEVICE))
        funcs.append((name,lambda net=net:net(b[:,:,0]),sum(p.numel() for p in net.parameters())))
    rows=[]
    for name,fn,n in funcs:
        for _ in range(5):
            fn()
        sync()
        times=[]
        for _ in range(25):
            t=time.perf_counter();fn();sync()
            times.append(1000*(time.perf_counter()-t)/len(h))
        rows.append(dict(arm=name,parameters=n,device=torch.cuda.get_device_name() if DEVICE=="cuda" else "cpu",
                         batch=len(h),repeats=len(times),p10_ms=np.quantile(times,.1),median_ms=np.median(times),
                         p90_ms=np.quantile(times,.9)))
    pd.DataFrame(rows).to_csv(OUT/"latency.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    setup()
    main()
