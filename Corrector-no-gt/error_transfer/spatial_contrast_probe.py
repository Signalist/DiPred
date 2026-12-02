"""Locate causal effects of refreshing the established signed temporal contrast."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .contrast_evolution import release,use_contrast
from .contrast_evolution_score import load
from .data import ROOT,Episodes

R=ROOT/"results"
TAG="spatial_contrast_probe"
REGIONS=("all","upstream","middle","downstream")
ARMS=("dynamic","fixed_all","upstream","middle","downstream")


def masks(x):
    cols=torch.arange(x.size(-1),device=x.device)
    masks=[cols<21,(cols>=21)&(cols<43),cols>=43]
    return {"all":torch.ones_like(masks[0]),**dict(zip(REGIONS[1:],masks))}


def ranges():
    return [(1,20),(21,40),(41,80),(21,200),(161,200),(201,400)]


@torch.inference_mode()
def score(native,ds,seed,role):
    net,hs=load("dynamic",seed,native)
    H=400 if role=="dev" else 200
    cases=ds.cases(H,role,seed)
    if role=="fit":cases=cases[(0 if seed==42 else 1)::4]
    inv=[];closed=[];trace=[]
    def calls(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(calls)
    try:
        for c in cases:
            seq=ds.load([c],H);start=seq[:,:,:20].contiguous();bins=masks(start)
            for arm in ARMS if role=="dev" else ("dynamic",):
                h=start;state=None;prev_error=None
                for t in range(0,H,20):
                    trace.clear()
                    before=state
                    q,state,(base,g,d)=release(net,native,h,state,"dynamic",True)
                    assert trace==[99,66,33,0]
                    old=use_contrast(d,before,"initial_sign")
                    effect=g*(old-d)
                    selected=effect if arm=="fixed_all" else (effect*bins[arm] if arm in bins else 0.)
                    h=(q+selected).contiguous()
                    y=seq[:,:,20+t:40+t];err=h-y;means=err.mean(2)
                    sample=dict(seed=seed,file=c["file"],condition=c["re"],origin=c["start"],t=t)
                    if role=="dev":
                        for region,cut in bins.items():
                            e=err[...,cut]
                            mean=e.mean(2,keepdim=True)
                            window_delta=(means-prev_error)[...,cut] if prev_error is not None else None
                            closed.append(dict(**sample,region=region,arm=arm,mse=float(e.square().mean()),
                               mean=float(mean.square().mean()),wave=float((e-mean).square().mean()),
                               window_delta=float(window_delta.square().mean()) if window_delta is not None else np.nan))
                    if arm=="dynamic":
                        flips=(old>=0)!=(d>=0)
                        previous=d if before is None else before[1]
                        levels=(d-previous).abs()
                        # Median uses the current and previous forecast only, for each condition and window.
                        scale=levels.flatten(1).median(1).values[:,None,None,None,None]
                        for region,cut in bins.items():
                            for event,selector in (("all",torch.ones_like(flips)),("flip",flips),
                                                    ("small_innovation",flips&(levels<=scale)),
                                                    ("large_innovation",flips&(levels>scale))):
                                filt=selector[...,cut]
                                e=err[...,cut];delta=effect[...,cut]*filt
                                origin=e.square().mean()
                                gap=(2*e*delta+delta.square()).mean()
                                projected=delta-delta.mean(2,keepdim=True)
                                wave=e-e.mean(2,keepdim=True)
                                inv.append(dict(**sample,region=region,event=event,mse=float(origin),gain=float(gap),
                                    wave=float((2*wave*projected+projected.square()).mean()),rate=float(filt.float().mean()),
                                    exposure=float(delta.square().mean())))
                    prev_error=means
    finally:hook.remove()
    for series,label in ((inv,"local"),(closed,"closed")):
        if series:pd.DataFrame(series).assign(weight_sha256=hs).to_csv(R/f"{TAG}_{role}_{seed}_{label}.csv.gz",index=False)
    print(role,seed,len(cases),flush=True)


def summarize():
    local=[];online=[]
    for seed in (42,7):
        for role in ("fit","dev"):
            d=pd.read_csv(R/f"{TAG}_{role}_{seed}_local.csv.gz")
            for lo,hi in ranges():
                for (region,event),f in d[(d.t>=lo-1)&(d.t<hi)].groupby(["region","event"]):
                    a=f.groupby(["condition","file"])[["mse","gain","wave","exposure","rate"]].mean().groupby(level=0).mean()
                    for c,v in [("equal_Re",a.mean()),*a.iterrows()]:
                        local.append(dict(role=role,seed=seed,lo=lo,hi=hi,condition=c,region=region,event=event,
                                          gain_pct=100*v.gain/v.mse,wave_pp=100*v.wave/v.mse,rate=v.rate,exposure=v.exposure))
        d=pd.read_csv(R/f"{TAG}_dev_{seed}_closed.csv.gz")
        cols=["mse","mean","wave","window_delta"]
        keys=["file","condition","origin","t","region"]
        base=d[d.arm=="dynamic"]
        for arg in ARMS[1:]:
            other=d[d.arm==arg]
            a=base.merge(other[keys+cols],on=keys,validate="one_to_one",suffixes=("","_ref"))
            assert len(a)==24*20*len(REGIONS)
            for lo,hi in ranges():
                for region,z in a[(a.t>=lo-1)&(a.t<hi)].groupby("region"):
                    q=z.groupby(["condition","file"])[cols+[v+"_ref" for v in cols]].mean().groupby(level=0).mean()
                    for c,v in [("equal_Re",q.mean()),*q.iterrows()]:
                        online.append(dict(seed=seed,lo=lo,hi=hi,region=region,control=arg,condition=c,
                                           gain_pct=100*(v.mse_ref-v.mse)/v.mse_ref,
                                           wave_pp=100*(v.wave_ref-v.wave)/v.mse_ref,
                                           change_pct=100*(1-v.window_delta/v.window_delta_ref) if lo>1 else np.nan))
    for frame,name in ((local,"local_summary"),(online,"closed_summary")):
        pd.DataFrame(frame).to_csv(R/f"{TAG}_{name}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["score","summary"]);a=p.parse_args()
    if a.task=="summary":summarize()
    else:
        n=Native()
        for role in ("fit","dev"):
            ds=Episodes("dipred",role)
            for seed in (42,7):score(n,ds,seed,role)
