"""Measure the directional capacity of the final denoising change on reached histories."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import avg_pool2d

from flow import Native
from .data import Episodes
from .decoder_stage_message import R,TAG,load,release


@torch.inference_mode()
def evaluate(native,ds,seed):
    net,checksum=load(native,"ordered",seed)
    rows=[]
    for c in ds.cases(200,"dev"):
        sequence=ds.load([c],200)
        h=sequence[:,:,:20].contiguous()
        for t in range(0,200,20):
            h,(point,direct,message,update)=release(native,net,h,"ordered")
            error=sequence[:,:,20+t:40+t]-(point+direct)
            mv=message-message.mean(2,keepdim=True)
            wave=update-update.mean(2,keepdim=True)
            target=error-error.mean(2,keepdim=True)
            cov=(wave*target).mean(2)
            en=wave.square().mean(2)
            base=float(error.square().mean())
            gain=float((2*message*error-message.square()).mean())
            wave_gain=float((2*mv*target-mv.square()).mean())
            for side in (1,4,8):
                co,energy=(avg_pool2d(z,side) for z in (cov,en))
                a=co/energy.clamp_min(1e-20)
                for cap in (.5,1.,2.):
                    alpha=a.clamp(-cap,cap)
                    positive=a.clamp(0,cap)
                    score=lambda w:float((2*w*co-w.square()*energy).mean())
                    rows.append(dict(seed=seed,file=c["file"],origin=c["start"],condition=c["re"],t=t,base=base,
                                     learned=gain,learned_wave=wave_gain,tile=side,cap=cap,signed=score(alpha),
                                     positive=score(positive),weight_sha256=checksum))
    return pd.DataFrame(rows)


def summarize(d):
    rows=[]
    for (seed,tile,cap),g in d.query("20<=t<200").groupby(["seed","tile","cap"]):
        by=g.groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
        for cond,x in [("equal_Re",by.mean()),*by.iterrows()]:
            rows.append(dict(seed=seed,tile=tile,cap=cap,condition=cond,learned_pp=100*x.learned/x.base,
                learned_wave_pp=100*x.learned_wave/x.base,oracle_signed_pp=100*x.signed/x.base,
                oracle_positive_pp=100*x.positive/x.base,sign_value_pp=100*(x.signed-x.positive)/x.base))
    return pd.DataFrame(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);a=p.parse_args()
    native=Native();ds=Episodes("dipred","dev")
    d=pd.concat([evaluate(native,ds,seed) for seed in a.seeds])
    d.to_csv(R/f"{TAG}_limits.csv.gz",index=False)
    s=summarize(d);s.to_csv(R/f"{TAG}_limits_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and cap==1.0').round(3).to_string(index=False))
