"""Locate signed within-window residual information on the matched Simple head's own history."""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from flow import Native, sha
from .data import Episodes, ROOT
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from .simple_res_dynamics import SCALE, TAG as MODEL_TAG, initial, paths

TAG="simple_res_local_signal"
REGIONS=((0,11),(11,21),(21,32))
PERIODS=((21,40),(21,200),(161,200))
ARMS=("legal_only","measured","magnitude","wrong_origin","first_two","upstream","internal","matched_history")


class Projection:
    def __init__(self):
        self.y=cosine_basis(16,"cuda")[:6]
        self.global_x=cosine_basis(32,"cuda")[:12]
        self.regional=[cosine_basis(b-a,"cuda")[:4] for a,b in REGIONS]
        self.time=cosine_basis(10,"cuda")[1:5]

    def local(self,field,regions=(1,2)):
        coeff=[]
        for i in regions:
            a,b=REGIONS[i]
            coeff.append((self.y@field[...,a:b].double()@self.regional[i].T).flatten(1))
        return torch.cat(coeff,1)

    def late(self,field):
        spatial=self.y@field[:,:,10:].double()@self.global_x.T
        return torch.einsum("kt,bctyx->bckyx",self.time,spatial).flatten(1)


def pool(v):
    return F.avg_pool3d(v,(1,2,2),(1,2,2))


def match_increment(history,point):
    # At each cell compare forecast frames 8 and 9 to successive pairs in the
    # published history. The following history increments are already available.
    center=history.mean(2,keepdim=True)
    wave=(history-center).square().mean((1,2,3,4),keepdim=True).clamp_min(.004**2).sqrt()
    change=history.diff(dim=2)
    unit=change.square().mean((1,2,3,4),keepdim=True).clamp_min(.0006**2).sqrt()
    dist=((history[:,:,1:-1]-point[:,:,8:9])/wave).square().mean(1)
    dist=dist+((change[:,:,:-1]-(point[:,:,8:9]-point[:,:,7:8]))/unit).square().mean(1)
    weights=torch.softmax(-dist,dim=1)
    return (weights[:,None]*change[:,:,1:]).sum(2)


@torch.inference_mode()
def collect(ds,role,seed,model,native,grid):
    rows=[]
    chunks={key:[] for key in ("common","late",*ARMS[1:])}
    cases=ds.cases(200,"fit" if role=="source" else "dev",seed)
    for file in sorted({r["file"] for r in cases}):
        batch=[r for r in cases if r["file"]==file]
        assert len(batch) in (2,4) and len({r["start"] for r in batch})==len(batch)
        seq=ds.load(batch,200)
        history=seq[:,:,:20].contiguous()
        for j in range(10):
            native_field=native(history)
            hn=(history-native.mean)/native.std
            pn=(native_field-native.mean)/native.std
            feature=model.net[:4](torch.cat((hn,pn),1).contiguous(memory_format=torch.channels_last_3d))
            field=(native_field+SCALE*model.net[4](feature)).contiguous()
            if j>0:
                h,p,n=(pool(v) for v in (history,field,native_field))
                true=seq[:,:,20*(1+j):20*(2+j)]
                error=pool(true-field)
                level=lambda z,i:z[:,:,i]-z[:,:,i-1]
                issued=level(p,9)
                actual=grid.local(level(error,9))
                wrong=actual.roll(len(batch)//2,0)
                known=torch.cat([grid.local(v) for v in (level(h,19),issued,level(n,9)-issued)],1)
                # Project the eight pre-output channels in the same spatial basis
                # to retain the signs and locations of their frame-to-frame changes.
                hidden=grid.local(level(pool(feature),9))
                sources=dict(common=known,late=grid.late(error),measured=actual,magnitude=actual.abs(),
                             wrong_origin=wrong,first_two=grid.local(level(error,1)),
                             upstream=grid.local(level(error,9),(0,)),internal=hidden,
                             matched_history=grid.local(match_increment(h,p)-issued))
                for key,z in sources.items():
                    chunks[key].append(z.cpu())
                mse=(true-field).square().mean((1,2,3,4)).cpu().tolist()
                rows.extend(dict(role=role,file=file,condition=r["re"],origin=r["start"],window=j+1,
                                 mse=v) for r,v in zip(batch,mse))
            history=field
    return pd.DataFrame(rows),{key:torch.cat(values).double() for key,values in chunks.items()}


def fit(x,y,wt):
    # All covariance scales, including nearly constant channels, come from the source.
    sqrt=wt.sqrt()[:,None]
    std=(x.square()*wt[:,None]).sum(0).sqrt()
    std=std.clamp_min(max(float(std.mean())*.02,1e-12))
    a=x/std*sqrt
    eye=torch.eye(x.shape[1],dtype=x.dtype)
    coef=torch.linalg.solve(a.T@a+.15*eye,a.T@(y*sqrt))
    return coef/std[:,None]


def analyze(source,dev,seed):
    train,z=source
    tab,v=dev
    weight=1/(train.groupby("condition").file.transform("nunique")*train.groupby("file").file.transform("size"))
    wt=torch.tensor(weight.to_numpy(),dtype=torch.float64)
    wt/=wt.sum()
    base=fit(z["common"],z["late"],wt)
    y=z["late"]-z["common"]@base
    ref=v["common"]@base
    before=v["late"]-ref
    denom=2*20*16*32
    pred_gain=(v["late"].square().sum(1)-before.square().sum(1))/denom
    records=[]; coefficients={"base":base}
    for arm in ARMS:
        if arm=="legal_only":
            prediction=torch.zeros_like(before)
        else:
            clean=fit(z["common"],z[arm],wt)
            coef=fit(z[arm]-z["common"]@clean,y,wt)
            prediction=(v[arm]-v["common"]@clean)@coef
            coefficients[arm]=(clean,coef)
        gain=(2*(before*prediction).sum(1)-prediction.square().sum(1))/denom
        records.append(tab.assign(seed=seed,arm=arm,added=gain.numpy(),baseline=pred_gain.numpy(),
                                  total=(gain+pred_gain).numpy()))
    d=pd.concat(records,ignore_index=True)
    res=[]
    for lo,hi in PERIODS:
        sub=d[((d.window-1)*20>=lo-1)&(d.window*20<=hi)]
        by=sub.groupby(["arm","condition","file"])[["mse","added","baseline","total"]].mean()
        by_re=by.groupby(["arm","condition"]).mean()
        eq=by_re.groupby("arm").mean().assign(condition="equal_Re").set_index("condition",append=True)
        stats=pd.concat([by_re,eq]).reset_index()
        for key in ("added","baseline","total"):
            stats[key+"_pct"]=100*stats[key]/stats.mse
        res.append(stats.assign(lo=lo,hi=hi))
    s=pd.concat(res,ignore_index=True)
    stem=f"{TAG}_{seed}"
    d.to_csv(ROOT/"results"/(stem+"_dev_windows.csv.gz"),index=False)
    s.to_csv(ROOT/"results"/(stem+"_summary.csv"),index=False)
    atomic_save(dict(readouts=coefficients,model_sha256=sha(paths("simple",seed)[0]),source_cases=train.to_dict("records")),
                ROOT/"weights"/(stem+".pt"))
    print(seed,s.query('lo==21 and hi==200 and condition=="equal_Re"')[["arm","added_pct","total_pct"]].to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    native=Native();grid=Projection()
    source,dev=(Episodes("dipred",role) for role in ("fit","dev"))
    assert not {r["file"] for r in source.rows}&{r["file"] for r in dev.rows}
    for seed in args.seeds:
        assert torch.load(paths("simple",seed)[1],map_location="cpu")["step"]==480
        net=initial(seed)
        net.load_state_dict(torch.load(paths("simple",seed)[0],map_location="cpu")["model"])
        net.eval()
        analyze(collect(source,"source",seed,net,native,grid),collect(dev,"dev",seed,net,native,grid),seed)
