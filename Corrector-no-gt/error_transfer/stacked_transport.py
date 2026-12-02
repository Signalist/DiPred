"""Add only signed dynamic residual transport to a frozen, calibrated single-path Corrector."""
import argparse
import time

import pandas as pd
import torch

from .calibrated_modes import SignedGain, file as calibration_asset
from .data import Episodes, ROOT, groups
from .metrics import record
from .probability_transport import MODES, Moments, Transport, asset, kernels, wave
from .refinement_response import seeds_for
from .single_diffusion import SingleDiffusion
from wake_audit.evaluate import configure


class IssuedDraw(SingleDiffusion):
    def draw(self,h,seeds=None,capture=False):
        self.field,extra=super().draw(h,seeds,capture)
        return self.field,extra


def weights_path(mode,seed):
    return ROOT/"weights"/f"stacked_transport_{mode}_s{seed}.pt"


class Stacked:
    def __init__(self,mode,seed=42,trained=True,base_seed=42,fitting=False):
        self.mode=mode
        self.base=SignedGain()
        self.base_w=torch.load(calibration_asset("ordered","speed_lead",base_seed),map_location="cuda")["w"]
        sampler=self.base.path.native
        self.base.path.native=IssuedDraw(sampler.native)
        ck=(dict(w=None,kernels=kernels(mode)) if fitting else
            torch.load(weights_path(mode,seed) if trained else asset(mode,seed),map_location="cuda"))
        self.w=ck["w"]
        self.model=Transport(mode,ck["kernels"],self.base.path)

    def begin(self,x,horizon,exclude=None):
        self.base.begin(x,horizon,"ordered",exclude)
        self.model.prepare(x)

    def step(self,t,seeds=None,action="plus"):
        h=self.base.path.strong.h
        p,f=self.base.predict(t,seeds,"full")
        p=self.base.release(t,p,f,"speed_lead",self.base_w,"full")
        v,p,f,q=self.model.release(t,h,self.base.path.native.field,p,self.w,action)
        return v,p,f,q

    @torch.inference_mode()
    def forecast(self,x,horizon,rows=None,noise=None,action="plus",observe=None):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.is_cuda or x.dtype!=torch.float32 or not len(x):
            raise ValueError("expected nonempty CUDA float32 physical velocities [batch,2,20,32,64]")
        if not 20<=horizon<=960 or horizon%20:raise ValueError("expected a complete 20-frame horizon through 960")
        if rows is None:rows=[dict(file=str(i),start=0) for i in range(len(x))]
        if len(rows)!=len(x):raise ValueError("one registered noise key for each physical release")
        self.begin(x,horizon)
        output=[]
        for t in range(0,horizon,20):
            h=self.base.path.strong.h
            v,p,_,_=self.step(t,seeds_for(rows,noise,t),action)
            if observe is not None:observe(t,h,v,p)
            output.append(v)
        return torch.cat(output,2)


@torch.inference_mode()
def fit(mode,seed,horizon,epochs):
    model=Stacked(mode,seed,trained=False,fitting=True)
    data=Episodes("dipred","fit")
    rows=data.cases(horizon,"fit",seed)
    counts=pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    start=time.perf_counter()
    model.w=None
    for e in range(epochs):
        stats=Moments()
        for batch in groups(rows,6):
            s=data.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            model.begin(x,horizon,[r["group"] for r in batch])
            mass=x.square().mean((1,2,3,4)).clamp_min(1e-6).rsqrt()/x.new_tensor([counts[r["re"]] for r in batch])
            for t in range(0,horizon,20):
                v,p,f,q=model.step(t,action="plus")
                if t:
                    # The deployed change is orthogonal to the current corrected
                    # fluctuation within each component. Train in that same space.
                    a=wave(p)[...,None]
                    axes=(2,3,4)
                    features=f-a*(f*a).sum(axes,keepdim=True)/a.square().sum(axes,keepdim=True).clamp_min(1e-15)
                    stats.add(features,q,wave(s[:,:,20+t:40+t]-p),mass)
        model.w=stats.solve()
        print("stacked fit",mode,seed,e+1,round(time.perf_counter()-start,1),flush=True)
    torch.save(dict(w=model.w.cpu(),kernels=[k.cpu() for k in (model.model.inside,model.model.across)],
                    source_files=sorted({r["file"] for r in rows}),seed=seed,base_train_seed=42,mode=mode,
                    epochs=epochs,seconds=time.perf_counter()-start,action="plus"),weights_path(mode,seed))


@torch.inference_mode()
def score(mode,seed,horizon,noise,actions,trained):
    model=Stacked(mode,seed,trained)
    ds=Episodes("dipred","dev")
    rows=ds.cases(horizon,"dev")
    tag="zero" if noise is None else f"noise{noise}"
    for act in actions:
        out=[]
        for batch in groups(rows,4):
            s=ds.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            model.begin(x,horizon)
            for t in range(0,horizon,20):
                v,p,_,_=model.step(t,seeds_for(batch,noise,t),act)
                y=s[:,:,20+t:40+t]
                if not torch.isfinite(v).all():raise ValueError((mode,t))
                record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                for j,row in enumerate(out[-len(batch):]):
                    delta=v[j]-p[j]
                    row.update(signed_work=float((delta*(y[j]-p[j])).mean()),increment_energy=float(delta.square().mean()))
        df=pd.DataFrame(out)
        label="trained" if trained else "transfer"
        df.to_csv(ROOT/"results/matched"/f"stacked_transport_dev_{horizon}_{mode}_s{seed}_{tag}_{label}_{act}.csv.gz",index=False)
        stat=[df[(df.t>=a)&(df.t<b)].groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean() for a,b in [(0,200),(20,200),(160,200),(0,horizon)]]
        print("development stacked",mode,seed,tag,label,act,stat,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--modes",nargs="+",choices=MODES,default=["paired"])
    p.add_argument("--actions",nargs="+",choices=("full","plus","minus","energy","early","clear","plus_early","plus_clear"),default=["plus"])
    p.add_argument("--transfer",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--noise-seed",type=int)
    a=p.parse_args()
    configure("cuda")
    for mode in a.modes:
        if a.task=="fit":fit(mode,a.seed,a.horizon,a.epochs)
        else:score(mode,a.seed,a.horizon,a.noise_seed,a.actions,not a.transfer)
