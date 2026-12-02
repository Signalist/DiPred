"""Separate the estimated displacement from smoothing and value adjustment on its own history."""
import argparse

import pandas as pd
import torch

from .data import ROOT,Episodes,groups
from .field_warp import warp
from .full_residual import Forecast
from wake_audit.evaluate import configure


@torch.inference_mode()
def score(objective,seed):
    model=Forecast(32,"temporal",objective,seed)
    ds=Episodes("dipred","dev")
    results=[]
    for batch in groups(ds.cases(200,"dev"),4):
        seq=ds.load(batch,200)
        stack=[]
        model.net.observe_geometry=lambda *values:stack.append(values)
        v=model(seq[:,:,:20].contiguous(),200)
        assert len(stack)==10
        for j,(b,d,a,s) in enumerate(stack):
            t=20*j
            y=seq[:,:,20+t:40+t]
            vj=v[:,:,t:t+20]
            plus=warp(b,d)
            minus=warp(b,-d)
            e=(vj-y).square().mean((1,2,3,4))
            q=dict(actual=e,zero_shift=(a*b+s-y).square().mean((1,2,3,4)),
                   symmetric=(a*(plus+minus)*.5+s-y).square().mean((1,2,3,4)),
                   reverse=(a*minus+s-y).square().mean((1,2,3,4)),
                   static=(a*warp(b,d.mean(2,keepdim=True).expand_as(d))+s-y).square().mean((1,2,3,4)),
                   displacement_rms_px=d.square().sum(1).mean((1,2,3)).sqrt(),
                   time_varying_displacement_rms_px=(d-d.mean(2,keepdim=True)).square().sum(1).mean((1,2,3)).sqrt())
            torch.testing.assert_close(vj,a*plus+s,rtol=2e-5,atol=2e-7)
            for i,r in enumerate(batch):
                results.append(dict(file=r["file"],origin=r["start"],condition=r["re"],t=t,**{k:float(u[i]) for k,u in q.items()}))
    model.net.observe_geometry=None
    d=pd.DataFrame(results)
    d.to_csv(ROOT/"results"/f"full_residual_{objective}_same_history_s{seed}.csv.gz",index=False)
    x=d[d.t>=20].groupby(["condition","file"]).mean(numeric_only=True).groupby("condition").mean().mean()
    print({k:float(x[k]) for k in ("actual","zero_shift","symmetric","reverse","static","displacement_rms_px","time_varying_displacement_rms_px")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--objective",default="warp")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    configure("cuda")
    score(a.objective,a.seed)
