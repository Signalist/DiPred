"""Measure what spatially local readouts can express with legal phase directions."""
import argparse
import json

import pandas as pd
import torch
import torch.nn.functional as F

from flow import Native
from .data import Episodes, ROOT, groups
from .matched_full_score import load
from .residual_transport_basis import ARMS, features, centered, temporal_change
from .simple_res_dynamics import SCALE
from .spatial_contrast_projection import candidates

TAG="residual_transport_local"
R=ROOT/"results"


def fit_local(values, tile):
    u,v,y=values.unbind(2)

    def mean(z):
        return F.avg_pool2d(z.mean(2),tile)

    stats=tuple(mean(z) for z in (u.square(),u*v,v.square(),u*y,v*y))
    return mean(y.square()),candidates(stats,1.)[-1]


@torch.inference_mode()
def gather(native,dev,seed):
    model,ref,_=load(native,"independent",seed)
    out=[]
    trace=[]

    def count(_,args):
        if not trace:
            assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(count)
    try:
        cases=dev.cases(200,"dev")
        for batch in groups(cases,4):
            truth=dev.load(batch,200)
            history=truth[:,:,:20].contiguous()
            ctx=model.prepare(history)
            for t in range(0,200,20):
                trace.clear()
                raw,a,b=model.issue(native,ctx,history,t)
                assert trace==[99,66,33,0]
                q=(raw+a+b).contiguous()
                if t:
                    error=((truth[:,:,20+t:40+t]-q)/SCALE).unsqueeze(2)
                    for arm in ARMS:
                        directions=features(history,raw,a+b,arm)[:,:,3:]
                        z=torch.cat((directions,error),dim=2).double()
                        for target,field in (("field",z),("wave",centered(z)),("change",temporal_change(z))):
                            for tile in (4,8):
                                base,gain=fit_local(field,tile)
                                values=torch.stack((base.mean((1,2,3)),gain.mean((1,2,3))),dim=1).tolist()
                                for case,(b0,g) in zip(batch,values):
                                    out.append(dict(seed=seed,arm=arm,target=target,tile=tile,t=t,file=case["file"],
                                                    condition=case["re"],origin=case["start"],base=b0,gain=g))
                history=q
    finally:
        hook.remove()
    return pd.DataFrame(out),dict(seed=seed,parent_sha256=ref,sample_calls=len(cases)*40)


def summary(rows):
    report=[]
    for (seed,arm,target,tile),d in rows.groupby(["seed","arm","target","tile"]):
        for lo,hi in ((21,40),(21,200),(161,200)):
            x=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file"])[["base","gain"]].mean().groupby(level=0).mean()
            for re,v in [("equal_Re",x.mean()),*x.iterrows()]:
                report.append(dict(seed=seed,arm=arm,target=target,tile=tile,lo=lo,hi=hi,condition=re,
                                   gain_pct=100*v.gain/v.base))
    t=pd.DataFrame(report)
    t.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(t.query('lo==21 and hi==200 and condition=="equal_Re"').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=(42,7))
    a=p.parse_args()
    native=Native()
    dev=Episodes("dipred","dev")
    clips,meta=[],[]
    for seed in a.seeds:
        table,details=gather(native,dev,seed)
        clips.append(table)
        meta.append(details)
    result=pd.concat(clips,ignore_index=True)
    result.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    (R/f"{TAG}_calls.json").write_text(json.dumps(meta,indent=2)+"\n")
    summary(result)
