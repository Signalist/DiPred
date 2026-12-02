"""Fit and roll the inferred late-parent trend using measured child velocities only."""
import argparse
from time import perf_counter
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes,ROOT,groups
from .full_residual_learned_release import summarize as rollout_summary
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_measured_driver import predict
from .full_residual_native_tangent import linearized,wave
from .metrics import record
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


ARMS=("current","local_trend","late_tangent","early_tangent")


def source_driver():
    # Load only the one shared physical-velocity filter needed by the release.
    with np.load(ROOT/"weights/full_residual_measured_driver.npz") as data:
        return torch.tensor(data["global_filter"][0:1],device="cuda",dtype=torch.float32)


def direction(old_h,h,driver):
    proxy=predict(old_h,driver,0)[:,:,10:]-wave(h)[:,:,10:]
    time=torch.arange(10,device=h.device,dtype=h.dtype).view(1,1,10,1,1)-4.5
    slope=(proxy*time).sum(2,keepdim=True)/time.square().sum()
    d=torch.cat((torch.zeros_like(proxy),slope*time),2)
    return d,slope[:,:,0]


def features(p,b,arm,slope,derivative):
    base=[wave(v).flatten(1,2).flatten(2) for v in (p,b)]
    if arm=="local_trend":
        base.append(F.unfold(slope,3,padding=1))
    elif arm!="current":
        base.append(wave(derivative).flatten(1,2).flatten(2))
    return torch.cat(base,1)


def weightfile(seed):
    return ROOT/"weights"/f"full_residual_trend_release_{seed}.npz"


@torch.inference_mode()
def fit(model,source,driver,seed):
    sampler=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=sampler
    single=SingleDiffusion(sampler.native)
    sums,counts={},{}
    reports=[]
    for batch in groups(source.cases(200,"fit",seed),4):
        assert len({r["file"] for r in batch})==1
        s=source.load(batch,200)
        x=s[:,:,:20].contiguous()
        snaps=[]
        def keep(t,h,p):
            assert torch.equal(h,x if t==0 else snaps[-1][2])
            snaps.append((h,sampler.field,p))
        predict_without_source_donors(model,x,10,batch,keep)
        for j in range(1,10):
            h,b,p=snaps[j]
            d,slope=direction(snaps[j-1][0],h,driver)
            v,late=linearized(single.draw,h,d)
            other,early=linearized(single.draw,h,d.roll(10,2))
            assert (b-v).abs().max()<5e-6 and (b-other).abs().max()<5e-6
            e=wave(s[:,:,20*(j+1):20*(j+2)]-p).flatten(1,2).flatten(2)
            for arm in ARMS:
                z=features(p,b,arm,slope,early if arm=="early_tangent" else late)
                arr=torch.cat((z,e),1).double().transpose(0,1).reshape(z.size(1)+40,-1)
                moment=(arr@arr.T/arr.size(1)).cpu().numpy()
                key=(arm,min(j,3),batch[0]["re"])
                if key not in sums:
                    sums[key]=moment
                    counts[key]=1
                else:
                    sums[key]+=moment
                    counts[key]+=1
    fitted={}
    regimes=sorted({r["re"] for r in source.rows})
    for arm in ARMS:
        for stage in (1,2,3):
            moment=np.mean([sums[arm,stage,r]/counts[arm,stage,r] for r in regimes],axis=0)
            xx=moment[:-40,:-40]
            ridge=.03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
            w=np.linalg.solve(xx+np.diag(ridge)+np.eye(len(xx))*1e-16,moment[:-40,-40:])
            fitted[f"{arm}_{stage}"]=w.T.astype("float32")
            reports.append(dict(seed=seed,arm=arm,stage=stage,source_cases=len(source.cases(200,"fit",seed)),
                                mean_fit_gain=float(np.sum(w*(2*moment[:-40,-40:]-xx@w))/40)))
    # Package only the global first-window filter. No source-specific asset is needed at deployment.
    np.savez_compressed(weightfile(seed),driver=driver.cpu().numpy(),**fitted)
    return reports


class TrendDraw(SingleDiffusion):
    def begin(self,driver,arm):
        self.driver,self.arm=driver,arm
        self.old_h=None
        self.field=self.derivative=self.slope=None

    def draw(self,h,seeds=None,capture=False):
        if self.old_h is not None and self.arm!="current":
            d,self.slope=direction(self.old_h,h,self.driver)
            if self.arm=="early_tangent":
                d=d.roll(10,2)
            if self.arm!="local_trend":
                self.field,self.derivative=linearized(super().draw,h,d)
            else:
                self.field,_=super().draw(h)
        else:
            self.field,_=super().draw(h)
        self.old_h=h
        return self.field,[]


class Release:
    def __init__(self,seed,arm):
        self.model=Forecast()
        self.arm=arm
        self.sampler=TrendDraw(self.model.gain.path.native.native)
        self.model.gain.path.native=self.sampler
        with np.load(weightfile(seed)) as data:
            self.driver=torch.tensor(data["driver"],device="cuda")
            self.w={i:torch.tensor(data[f"{arm}_{i}"],device="cuda") for i in (1,2,3)}

    @torch.inference_mode()
    def __call__(self,x,horizon,observe=None):
        g=self.model.gain
        g.begin(x,horizon,self.model.mode)
        self.sampler.begin(self.driver,self.arm)
        pred=[]
        last=x
        for t in range(0,horizon,20):
            assert torch.equal(g.path.strong.h,last)
            raw,f=g.predict(t,None,self.model.action)
            p=g.release(t,raw,f,self.model.cal,self.model.w,self.model.action)
            if t:
                z=features(p,self.sampler.field,self.arm,self.sampler.slope,self.sampler.derivative)
                v=(p+wave((self.w[min(t//20,3)]@z).reshape_as(p))).contiguous()
            else:
                v=p
            assert v.isfinite().all()
            g.path.strong.h=v
            last=v
            if observe is not None:
                observe(t,v)
            pred.append(v)
        return torch.cat(pred,2)


@torch.inference_mode()
def score(ds,seed):
    rows=[]
    for arm in ARMS:
        model=Release(seed,arm)
        for batch in groups(ds.cases(400,"dev"),4):
            seq=ds.load(batch,400)
            labels=[]
            def count(_,args):
                labels.append(int(args[1][0]))
            def obs(t,p):
                record(rows,"dipred",seed,"dev",arm,batch,t,p,seq[:,:,20+t:40+t])
            hook=model.sampler.native.net.net.register_forward_pre_hook(count)
            try:
                model(seq[:,:,:20].contiguous(),400,obs)
            finally:
                hook.remove()
            assert labels==[99,66,33,0]*20
    return pd.DataFrame(rows).assign(alpha=1.)


@torch.inference_mode()
def costs():
    ds=Episodes("dipred","dev")
    x=ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    out=[]
    for arm in (*ARMS,"corrected"):
        model=Forecast() if arm=="corrected" else Release(42,arm)
        times=[]
        for j in range(15):
            if j==3:
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            then=perf_counter()
            model(x,200)
            torch.cuda.synchronize()
            if j>=3:
                times.append((perf_counter()-then)*1000)
        params=0
        if arm!="corrected":
            params=sum(v.numel() for v in model.w.values())
            if arm!="current":
                params+=model.driver.numel()
        out.append(dict(arm=arm,device=torch.cuda.get_device_name(),batch=1,horizon=200,
            active_extra_coefficients=params,active_coefficient_bytes=params*4,
            all_controls_archive_bytes=weightfile(42).stat().st_size if arm!="corrected" else 0,
            native_calls=40,tangent_windows=9 if arm in ("late_tangent","early_tangent") else 0,
            median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    (ROOT/"results/full_residual_trend_cost.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


def experiment():
    p=ROOT/"results"
    source=Episodes("dipred","fit")
    dev=Episodes("dipred","dev")
    report=[]
    for seed in (42,7):
        report.extend(fit(Forecast(),source,source_driver(),seed))
        d=score(dev,seed)
        d.to_csv(p/f"full_residual_trend_rollout_{seed}.csv.gz",index=False)
        s=rollout_summary(d)
        s.to_csv(p/f"full_residual_trend_summary_{seed}.csv",index=False)
        print(s.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","gain_pct"]].to_string(index=False),flush=True)
    pd.DataFrame(report).to_csv(p/"full_residual_trend_fit.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cost",action="store_true")
    args=parser.parse_args()
    configure("cuda")
    if args.cost:
        costs()
    else:
        experiment()
