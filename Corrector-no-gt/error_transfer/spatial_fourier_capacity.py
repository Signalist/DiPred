"""Check the local capacity of the spatial phase direction separately from estimating it."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from .residual_change import dataset
from .spatial_contrast_projection import candidates
from .spatial_fourier_residual import PATCH,R,analyze,band_masks,synthesize

TAG="spatial_fourier_capacity"


def pool(x,tile):
    return F.avg_pool2d(x.mean(2),tile)


def moments(u,v,r,tile):
    return [pool(z,tile) for z in (u.square(),u*v,v.square(),r*u,r*v)]


def fit_early(u,v,r,tile,cap):
    a,b,c,d,e=moments(u[:,:,:2],v[:,:,:2],r[:,:,:2],tile)
    ridge=.05*(a+c)+.00005
    det=(a+ridge)*(c+ridge)-b.square()
    x=((c+ridge)*d-b*e)/det;y=((a+ridge)*e-b*d)/det
    alpha0=(d/(a+ridge)).clamp(-cap,cap)
    x,y=x.clamp(-cap,cap),y.clamp(-cap,cap)
    a,b,c,d,e=moments(u[:,:,2:],v[:,:,2:],r[:,:,2:],tile)
    return 2*alpha0*d-alpha0.square()*a,2*(x*d+y*e)-x.square()*a-y.square()*c-2*x*y*b


@torch.inference_mode()
def screen(seed,role):
    data=dataset(seed,role)
    cases=data["config"]["episodes"]
    r=data["e"]+data["x"][:,:,4:6]
    rows=[]
    for j in range(1,10):
        for ids in torch.arange(len(r),device="cuda").split(12):
            x=data["x"][ids,j,2:4];target=r[ids,j]-r[ids,j-1]
            a=analyze(x);f=band_masks(a)[0]
            q=a.new_full((PATCH//2+1,),-1j);q[0]=q[-1]=0
            u=synthesize(a*f).double();v=synthesize(a*f*q).double();y=target.double()
            for tile in (4,8):
                for cap in (.5,1.):
                    amp,_,phase=candidates(moments(u,v,y,tile),cap)
                    early_amp,early_phase=fit_early(u,v,y,tile,cap)
                    assert torch.all(phase>=amp-1e-12)
                    outcomes=(data["mse"][ids,j].double(),y.square().mean((1,2,3,4)),amp.mean((1,2,3)),
                              phase.mean((1,2,3)),early_amp.mean((1,2,3)),early_phase.mean((1,2,3)),
                              y[:,:,2:].square().mean((1,2,3,4)))
                    for idx,z in zip(ids.tolist(),torch.stack(outcomes,1).tolist()):
                        f0,o,c=cases[idx]
                        rows.append(dict(file=f0,origin=o,condition=c,seed=seed,role=role,t=20*j,tile=tile,cap=cap,
                                         **dict(zip(("base","target","amp","phase","early_amp","early_phase","late_target"),z))))
    return pd.DataFrame(rows)


def summary(d):
    rows=[]
    for (role,seed,side,cap),a in d.groupby(["role","seed","tile","cap"]):
        x=a.groupby(["condition","file"])[["base","target","amp","phase","early_amp","early_phase","late_target"]].mean().groupby(level=0).mean()
        for c,v in [("equal_Re",x.mean()),*x.iterrows()]:
            rows.append(dict(role=role,seed=seed,tile=side,cap=cap,condition=c,amp_pp=100*v.amp/v.base,
                             phase_pp=100*v.phase/v.base,extra_pp=100*(v.phase-v.amp)/v.base,delta_r2=100*v.phase/v.target,
                             early_amp_pct=100*v.early_amp/v.late_target,early_phase_pct=100*v.early_phase/v.late_target))
    s=pd.DataFrame(rows);s.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(s.query('tile==4 and cap==1 and condition=="equal_Re"').round(3).to_string(index=False))


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--seeds",type=int,nargs="+",default=[42,7]);a=p.parse_args()
    d=pd.concat([screen(seed,role) for seed in a.seeds for role in ("fit","dev")])
    d.to_csv(R/f"{TAG}_files.csv.gz",index=False);summary(d)
