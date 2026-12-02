"""Trace where a one-window change of the temporal sign travels under ordinary feedback."""
import argparse

import pandas as pd
import torch

from flow import Native
from .contrast_evolution import release,use_contrast
from .contrast_evolution_score import load
from .data import Episodes,groups
from .spatial_contrast_probe import R,masks

TAG="spatial_contrast_pulse"
PULSES=(20,100)
HORIZON=320


@torch.inference_mode()
def score(n,ds,seed):
    net,checksum=load("dynamic",seed,n)
    trace=[];rows=[]
    def callee(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=n.net.net.register_forward_pre_hook(callee)
    try:
        for batch in groups(ds.cases(HORIZON,"dev"),4):
            seq=ds.load(batch,HORIZON);initial=seq[:,:,:20].contiguous();b=len(batch)
            bins=masks(initial)
            regions=list(bins)
            # Baseline and three interventions all receive the same release history until a pulse.
            for when in PULSES:
                h=initial;s=None
                for t in range(0,when,20):
                    trace.clear();h,s,_=release(net,n,h,s,"dynamic")
                    assert trace==[99,66,33,0]
                cols=torch.stack([bins[k] for k in regions[1:]])
                for t in range(when,HORIZON,20):
                    trace.clear();before=s
                    h,s,(_,g,d)=release(net,n,h,s,"dynamic",True)
                    assert trace==[99,66,33,0]
                    if t==when:
                        old=use_contrast(d,before,"initial_sign")
                        delta=(g*(old-d)).unsqueeze(0)*cols[:,None,None,None,None,:]
                        h=torch.cat((h,h+delta[0],h+delta[1],h+delta[2]),0).contiguous()
                        s=tuple(v.repeat(4,1,1,1,1) for v in s)
                    base,*interventions=h.split(b)
                    truth=seq[:,:,20+t:40+t];err=base-truth
                    for source,trial in zip(regions[1:],interventions):
                        alt=trial-base
                        for dest,mask in bins.items():
                            err_sub=err[...,mask];a=alt[...,mask]
                            power=lambda z:z.mean((1,2,3,4))
                            estimates=torch.stack((power(err_sub.square()),power(2*err_sub*a+a.square()),
                                                   power(a.square()),power(a.mean(2,keepdim=True).square())),1).tolist()
                            for c,v in zip(batch,estimates):
                                vals=dict(zip(("mse","delta_mse","pulse_energy","pulse_mean_energy"),v))
                                rows.append(dict(file=c["file"],condition=c["re"],origin=c["start"],pulse_at=when,
                                    lag=(t-when)//20,source=source,destination=dest,seed=seed,**vals))
    finally:hook.remove()
    d=pd.DataFrame(rows);assert not d.duplicated(["file","origin","pulse_at","lag","source","destination"]).any()
    d.assign(weight_sha256=checksum).to_csv(R/f"{TAG}_{seed}.csv.gz",index=False)
    print(seed,len(d),flush=True)


def summary():
    out=[]
    for seed in (42,7):
        d=pd.read_csv(R/f"{TAG}_{seed}.csv.gz")
        for (src,dest,when,lag),z in d.groupby(["source","destination","pulse_at","lag"]):
            a=z.groupby(["condition","file"])[["mse","delta_mse","pulse_energy","pulse_mean_energy"]].mean().groupby(level=0).mean()
            for c,v in [("equal_Re",a.mean()),*a.iterrows()]:
                out.append(dict(seed=seed,source=src,destination=dest,pulse_at=when,lag=lag,condition=c,
                                mse_increase_pct=100*v.delta_mse/v.mse,pulse_rms=v.pulse_energy**.5,
                                mean_energy_fraction=v.pulse_mean_energy/v.pulse_energy if v.pulse_energy>0 else 0.))
    df=pd.DataFrame(out)
    # A spatial pulse has exactly zero support outside its selected region in that window.
    other=df[(df.lag==0)&(df.source!=df.destination)&(df.destination!="all")]
    assert other.pulse_rms.max()==0.
    df.to_csv(R/f"{TAG}_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["score","summary"]);a=p.parse_args()
    if a.task=="summary":summary()
    else:
        n=Native();ds=Episodes("dipred","dev")
        for seed in (42,7):score(n,ds,seed)
