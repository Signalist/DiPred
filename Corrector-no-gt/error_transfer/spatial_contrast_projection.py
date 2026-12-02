"""Measure error directions expressible by local and neighborhood innovations on the same history."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from flow import Native
from .contrast_evolution import release
from .contrast_evolution_score import load
from .data import Episodes,groups
from .spatial_contrast_probe import R


def candidates(stats,cap):
    a,b,c,u,v=stats
    scalar=(u/a.clamp_min(1.e-20)).clamp(-cap,cap)
    local_gain=2*scalar*u-scalar.square()*a
    linear=(v/c.clamp_min(1.e-20)).clamp(-cap,cap)
    remote_gain=2*linear*v-linear.square()*c
    # The interior stationary point and exact maxima of the four rectangle edges
    # include every possible optimum of the concave two-amplitude objective.
    det=a*c-b.square()
    valid=det>1.e-20
    left=(c*u-b*v)/det.clamp_min(1.e-20)
    right=(a*v-b*u)/det.clamp_min(1.e-20)
    def gain(x,y):
        return 2*x*u+2*y*v-x.square()*a-y.square()*c-2*x*y*b
    prior=torch.where(valid&(left.abs()<=cap)&(right.abs()<=cap),gain(left,right),torch.zeros_like(a))
    possibilities=[prior,local_gain,remote_gain]
    for edge in (-cap,cap):
        direction_left=(u-b*edge)/a.clamp_min(1.e-20)
        direction_right=(v-b*edge)/c.clamp_min(1.e-20)
        possibilities.extend((gain(direction_left.clamp(-cap,cap),torch.full_like(a,edge)),
                              gain(torch.full_like(a,edge),direction_right.clamp(-cap,cap))))
    return local_gain,remote_gain,torch.stack(possibilities).amax(0)


@torch.inference_mode()
def score(n,ds,seed,role):
    net,hs=load("dynamic",seed,n)
    cases=ds.cases(200,role,seed)
    if role=="fit":cases=cases[(0 if seed==42 else 1)::4]
    rows=[];trace=[]
    def hook(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook_handle=n.net.net.register_forward_pre_hook(hook)
    try:
        for batch in groups(cases,4):
            seq=ds.load(batch,200);h=seq[:,:,:20].contiguous();state=None
            for t in range(0,200,20):
                before=state;trace.clear()
                h,state,(_,g,d)=release(net,n,h,state,"dynamic",True)
                assert trace==[99,66,33,0]
                if before is None:continue
                y=seq[:,:,20+t:40+t];target=(y-h).double()
                delta=(d-before[1]).squeeze(2)
                near=(9*F.avg_pool2d(F.pad(delta,(1,1,1,1),mode="replicate"),3,stride=1)-delta)/8
                left=(g*delta.unsqueeze(2)).double()
                designs=dict(signed=near,unsigned=torch.where(delta>=0,near.abs(),-near.abs()))
                for tile in (1,4,8):
                    def pool(z):
                        return F.avg_pool2d(z.mean(2),tile)
                    denom=pool(target.square())
                    for a,z in designs.items():
                        right=(g*z.unsqueeze(2)).double()
                        stats=[pool(q) for q in (left.square(),left*right,right.square(),target*left,target*right)]
                        for cap in (.5,1.,2.):
                            u,v,best=candidates(stats,cap)
                            assert torch.all(best>=torch.maximum(u,v)-1.e-13)
                            for region,slice_ in (("all",slice(None)),("downstream",slice(48//tile,64//tile))):
                                q=torch.stack([x[...,slice_].mean((1,2,3)) for x in (denom,u,v,best)],1)
                                for c,vals in zip(batch,q.tolist()):
                                    rows.append(dict(seed=seed,file=c["file"],origin=c["start"],condition=c["re"],t=t,
                                                     region=region,arm=a,tile=tile,cap=cap,
                                                     base=vals[0],local=vals[1],neighbor=vals[2],joint=vals[3]))
    finally:hook_handle.remove()
    pd.DataFrame(rows).assign(weight_sha256=hs).to_csv(R/f"spatial_contrast_projection_{role}_{seed}.csv.gz",index=False)


def summarize():
    out=[]
    for seed in (42,7):
        for role in ("fit","dev"):
            d=pd.read_csv(R/f"spatial_contrast_projection_{role}_{seed}.csv.gz")
            for (a,t,c,region),z in d.groupby(["arm","tile","cap","region"]):
                v=z.groupby(["condition","file"])[["base","local","neighbor","joint"]].mean().groupby(level=0).mean()
                for cond,y in [("equal_Re",v.mean()),*v.iterrows()]:
                    out.append(dict(seed=seed,role=role,tile=t,cap=c,arm=a,condition=cond,region=region,
                                    local_pp=100*y.local/y.base,neighbor_pp=100*y.neighbor/y.base,
                                    joint_pp=100*y.joint/y.base,over_local_pp=100*(y.joint-y.local)/y.base))
    pd.DataFrame(out).to_csv(R/"spatial_contrast_projection_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["score","summary"]);a=p.parse_args()
    if a.task=="summary":summarize()
    else:
        n=Native()
        for role in ("fit","dev"):
            ds=Episodes("dipred",role)
            for seed in (42,7):score(n,ds,seed,role)
