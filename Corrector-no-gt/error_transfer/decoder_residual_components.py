"""Decompose the latent readout's effect on the same observed forecast history."""
import argparse

import pandas as pd
import torch

from .decoder_residual import data
from .decoder_residual_closed import R,trained


@torch.inference_mode()
def compare(seed,width):
    ds=data("dev",seed)
    models={arm:trained(arm,seed,width,"common")[0] for arm in ("latent","final")}
    events=[]
    for inds in torch.arange(len(ds["x"]),device="cuda").split(24):
        h=ds["x"][inds].float()
        latent,final=(models[a](h,ds[a][inds].float()).double() for a in ("latent","final"))
        error=ds["residual"][inds].double()-final
        delta=latent-final
        center=delta.mean(2,keepdim=True)
        wave=delta-center
        control=final-final.mean(2,keepdim=True)
        parallel=control*(wave*control).sum(2,keepdim=True)/control.square().sum(2,keepdim=True).clamp_min(1.e-22)
        orth=wave-parallel
        avg=lambda x:x.mean((1,2,3,4))
        gain=lambda x:avg(2*x*error-x.square())
        exact=gain(delta)
        parts=[gain(x) for x in (center,wave,parallel,orth)]
        assert torch.allclose(exact,parts[0]+parts[2]+parts[3],atol=1.e-9,rtol=1.e-7)
        denom=ds["base"][inds].double()+avg(final.square()-2*final*ds["residual"][inds])
        values=torch.stack((denom,exact,*parts,avg(orth.square())),1).tolist()
        for i,v in zip(inds.tolist(),values):
            f,p,c=ds["config"]["cases"][i//10]
            events.append(dict(seed=seed,origin=p,file=f,condition=c,t=20*(i%10),**dict(
                zip(("control_mse","gain","center","wave","parallel","orth","orth_energy"),v))))
    return pd.DataFrame(events)


def summarize(d):
    report=[]
    fields=["control_mse","gain","center","wave","parallel","orth","orth_energy"]
    for seed,z in d.groupby("seed"):
        for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
            g=z[(z.t>=lo-1)&(z.t<hi)].groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
            for cond,v in [("equal_Re",g.mean()),*g.iterrows()]:
                report.append(dict(seed=seed,condition=cond,lo=lo,hi=hi,**{k+"_pp":100*v[k]/v.control_mse for k in fields[1:]}))
    return pd.DataFrame(report)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=16)
    a=p.parse_args()
    out=pd.concat([compare(s,a.width) for s in (42,7)])
    out.to_csv(R/f"decoder_residual_components_w{a.width}.csv.gz",index=False)
    s=summarize(out);s.to_csv(R/f"decoder_residual_components_w{a.width}_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and lo==21 and hi==200').round(3).to_string(index=False))
