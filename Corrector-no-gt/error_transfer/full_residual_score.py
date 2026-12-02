"""Score complete autonomous 400-frame trajectories against independently rolled baselines."""
import argparse
import json
import os
import statistics
import time

import numpy as np
import pandas as pd
import torch

from .data import Episodes,ROOT,groups
from .full_residual import Forecast,name,weights
from .metrics import record
from .single_forecast import Forecast as Reference
from wake_audit.evaluate import configure


def build(arm):
    if arm in ("native","flat","corrected"):
        return Reference(arm)
    spec,_,action=arm.partition("@")
    width,kind,objective,seed,*tag=spec.split("-")
    model=Forecast(int(width),kind,objective,int(seed),*tag)
    if action:
        if objective not in ("warp","warpfirst") or action not in ("clear","reverse","symmetric","static"):
            raise ValueError(arm)
        model.net.warp_action=action
    return model


@torch.inference_mode()
def score(arms,h):
    ds=Episodes("dipred","dev")
    cases=ds.cases(h,"dev")
    for arm in arms:
        net=build(arm)
        rows_out=[]
        count=0
        for rows in groups(cases,4):
            seq=ds.load(rows,h)
            x=seq[:,:,:20].contiguous()
            def released(t,history,*values):
                nonlocal count
                p=values[-1]
                y=seq[:,:,20+t:40+t]
                if not p.isfinite().all():
                    raise FloatingPointError((arm,t))
                record(rows_out,"single_diffusion",0 if arm in ("native","flat","corrected") else int(arm.partition("@")[0].split("-")[3]),
                       "dev",arm,rows,t,p,y)
                count+=len(rows)
            net(x,h,observe=released)
        assert count==len(cases)*h//20
        df=pd.DataFrame(rows_out)
        path=ROOT/"results/matched"/f"full_residual_dev_{h}_{arm}.csv.gz"
        tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
        df.to_csv(tmp,index=False,compression="gzip")
        os.replace(tmp,path)
        print(arm,h,df.mse.mean(),flush=True)


def summarize(h):
    directory=ROOT/"results/matched"
    prefix=f"full_residual_dev_{h}_"
    key=["condition","file","origin","t"]
    ref=pd.read_csv(directory/f"{prefix}corrected.csv.gz")[key+["mse","dc"]].rename(columns={"mse":"baseline","dc":"ref_dc"})
    results=[]
    for p in sorted(directory.glob(prefix+"*.csv.gz")):
        d=pd.read_csv(p)
        x=d.merge(ref,on=key,validate="one_to_one")
        assert len(x)==len(ref)==len(d) and np.isfinite(x.mse).all()
        arm=d.arm.iloc[0]
        x["gain"]=x.baseline-x.mse
        x["mean_gain"]=x.ref_dc-x.dc
        x["dynamic_gain"]=x.gain-x.mean_gain
        cols=["mse","dc","baseline","gain","mean_gain","dynamic_gain"]
        for low,high in ((1,20),(21,40),(41,80),(81,160),(161,200),(21,200),(1,200),(201,400),(1,400)):
            if high>h:
                continue
            files=x[(x.t>=low-1)&(x.t<high)].groupby(["condition","file"])[cols].mean()
            grouped=files.groupby("condition").mean()
            for re,v in [("equal_Re",grouped.mean()),*grouped.iterrows()]:
                f=files if re=="equal_Re" else files.xs(re)
                results.append(dict(arm=arm,condition=re,lo=low,hi=high,files=len(f),better=int((f.gain>0).sum()),
                                    pct=100*v.gain/v.baseline,mean_pct=100*v.mean_gain/v.baseline,
                                    dynamic_pct=100*v.dynamic_gain/v.baseline,**v.to_dict()))
    d=pd.DataFrame(results)
    d.to_csv(ROOT/"results"/f"full_residual_dev_{h}_summary.csv",index=False)
    print(d[(d.condition=="equal_Re")&(d.lo==21)&(d.hi==200)][["arm","mse","pct","mean_pct","dynamic_pct"]].to_string(index=False))


def contrasts(h):
    directory=ROOT/"results/matched"
    prefix=f"full_residual_dev_{h}_"
    pairs=[("32-temporal-direct-42","32-independent-direct-42"),("64-temporal-direct-42","64-independent-direct-42"),
           ("32-temporal-split-42","32-temporal-direct-42"),("32-temporal-warp-42","32-temporal-direct-42"),
           ("32-temporal-warpfirst-42","32-temporal-warp-42"),("64-independent-direct-42","64-independent-direct-42-one"),
           ("64-independent-direct-42-long","64-independent-direct-42"),("64-independent-direct-7","64-independent-direct-42"),
           ("32-temporal-direct-42-patch","32-temporal-direct-42"),("32-temporal-direct-42-patch","32-independent-direct-42-patch"),
           ("32-temporal-direct-42-support","32-temporal-direct-42"),
           ("32-temporal-direct-42-decoder","32-temporal-direct-42-issued"),
           ("32-temporal-direct-42-decoderunits","32-temporal-direct-42-decoder"),
           ("64-independent-future-42","64-independent-direct-42"),("64-independent-future-42","64-independent-blindfuture-42")]
    pairs.extend((("32-temporal-direct-42-recurrenceunits","32-independent-direct-42-recurrenceunits"),
                  ("32-temporal-direct-42-recurrenceunits","32-temporal-direct-42-decoderunits")))
    pairs.append(("32-temporal-direct-42-decoderphasechangeprefix","32-temporal-direct-42-decoderphaseabsoluteprefix"))
    pairs.extend((("32-temporal-direct-42-resolutionunits","32-independent-direct-42-resolutionunits"),
                  ("32-temporal-direct-42-resolutionunits","32-temporal-direct-42-resolutionbagunits")))
    for candidate,control in (("coupled","matched"),("coupled","timing"),("timing","matched")):
        pairs.append((f"32-temporal-direct-42-decoderrate{candidate}prefix",
                      f"32-temporal-direct-42-decoderrate{control}prefix"))
    for arm in ("32-temporal-warp-42","32-temporal-warpfirst-42"):
        pairs.extend((arm,arm+"@"+a) for a in ("clear","static","symmetric","reverse"))
    key=["file","condition","origin","t"]
    out=[]
    for candidate,control in pairs:
        paths=[directory/(prefix+a+".csv.gz") for a in (candidate,control)]
        if not all(p.is_file() for p in paths):
            continue
        a,b=[pd.read_csv(path)[key+["mse","dc"]] for path in paths]
        x=a.merge(b,on=key,suffixes=("_candidate","_control"),validate="one_to_one")
        assert len(x)==len(a)==len(b)
        x["gain"]=x.mse_control-x.mse_candidate
        x["mean"]=x.dc_control-x.dc_candidate
        x["within"]=x.gain-x["mean"]
        for lo,hi in ((1,20),(21,200),(161,200),(201,400),(1,400)):
            if hi>h:continue
            files=x[(x.t>=lo-1)&(x.t<hi)].groupby(["condition","file"])[["gain","mean","within","mse_control","mse_candidate"]].mean()
            by_re=files.groupby("condition").mean()
            for re,v in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
                f=files if re=="equal_Re" else files.xs(re)
                out.append(dict(candidate=candidate,control=control,condition=re,lo=lo,hi=hi,files=len(f),
                                better=int((f.gain>0).sum()),pct=100*v.gain/v.mse_control,
                                mean_pct=100*v["mean"]/v.mse_control,within_pct=100*v["within"]/v.mse_control,**v.to_dict()))
    pd.DataFrame(out).to_csv(ROOT/"results"/f"full_residual_dev_{h}_contrasts.csv",index=False)


@torch.inference_mode()
def costs(arms,suffix=""):
    if suffix and not suffix.isalnum():raise ValueError(suffix)
    ds=Episodes("dipred","dev")
    x=ds.load(ds.cases(200,"dev")[:1],200)[:,:,:20].contiguous()
    rows=[]
    for arm in arms:
        m=build(arm)
        native=m.sampler.native if isinstance(m,Reference) else m.base
        schedule=[]
        def count(layer,args,output):
            schedule.append(int(args[1][0]))
        last=x
        def feedback(t,history,*values):
            nonlocal last
            assert torch.equal(history,last)
            last=values[-1]
        hook=native.net.net.register_forward_hook(count)
        try:
            m(x,200,observe=feedback)
        finally:
            hook.remove()
        assert schedule==[99,66,33,0]*10
        for _ in range(3):
            m(x,200)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for _ in range(15):
            tic=time.perf_counter()
            m(x,200)
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-tic))
        nparams=sz=None
        if not isinstance(m,Reference):
            nparams=sum(p.numel() for p in m.net.parameters())
            width,kind,obj,seed,*tag=arm.partition("@")[0].split("-")
            sz=weights(int(width),kind,obj,int(seed),*tag).stat().st_size
        rows.append(dict(arm=arm,device=torch.cuda.get_device_name(),batch=1,horizon=200,calls=len(schedule),
                         self_feedback_windows=10,learned_corrector_parameters=nparams,deployment_file_bytes=sz,
                         median_ms=statistics.median(times),p90_ms=float(np.quantile(times,.9)),
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        del m,native,last
    filename="full_residual_cost"+("_"+suffix if suffix else "")+".json"
    (ROOT/"results"/filename).write_text(json.dumps(rows,indent=2)+"\n")
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("score","summary","cost"))
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--cost-suffix",default="")
    p.add_argument("--arms",nargs="+",default=["native","flat","corrected"])
    a=p.parse_args()
    configure("cuda")
    if a.task=="score":
        score(a.arms,a.horizon)
    elif a.task=="summary":
        summarize(a.horizon)
        contrasts(a.horizon)
    else:costs(a.arms,a.cost_suffix)
