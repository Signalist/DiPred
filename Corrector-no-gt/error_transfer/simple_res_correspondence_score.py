"""Evaluate learned transport, its matched controls, and interventions on complete releases."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import Native,sha
from .data import Episodes,ROOT
from .field_warp import warp
from .simple_res_velocity import VelocityCorrespondence
from .metrics import record
from .simple_res_correspondence import ARMS,POOL_ARMS,Correspondence,TAG,paths,sources
from .simple_res_dynamics import issue
from .simple_res_dynamics_score import PERIODS,model_for,paired
from .simple_res_window_changes import summarize as summarize_components
from . import simple_res_pool_long as longer

RESULTS=ROOT/"results"
INTERVENTIONS=("fixed","bag","permuted","reverse","symmetric")
RELEASES=("no_corrector","simple",*ARMS,*POOL_ARMS,*["moving@"+s for s in INTERVENTIONS],"fixed@uniform","fixed@permuted","bag@mean_message","bag@wave_message","bag@fixed","trend@bag","trend@mean_message","trend@wave_message","pool_fixed@shared","pool_fixed@swap_refs","pool_fixed@mean_message")


LONG_ARMS=tuple("long_"+a for a in longer.ARMS)


class Altered(nn.Module):
    def __init__(self,model,action):
        super().__init__()
        self.model=model
        self.action=action

    def forward(self,h,p):
        captured=[]
        self.model.observe=lambda k,d,g,m:captured.append((d,g,m))
        try:
            z=self.model(h,p)
        finally:
            self.model.observe=None
        values=sources(h,p,self.model.arm)
        if self.action in ("shared","swap_refs"):
            a,b=(v.mean(2,keepdim=True) for v in values)
            values=[(a+b)*.5,(a+b)*.5] if self.action=="shared" else [b,a]
        for v,(d,g,m) in zip(values,captured):
            if self.action in ("mean_message","wave_message"):
                z=z-m+m.mean(2,keepdim=True) if self.action=="mean_message" else z-m.mean(2,keepdim=True)
                continue
            if self.action=="permuted":
                source=v.roll(7,2)
                alt=source if self.model.arm=="fixed" else warp(source,d)
            elif self.action=="uniform":
                alt=v.mean(2,keepdim=True)
            elif self.action in ("drop_warp","shared","swap_refs"):
                alt=v
            elif self.action=="reverse":
                alt=warp(v,-d)
            elif self.action=="symmetric":
                alt=(warp(v,-d)+warp(v,d))*.5
            else:
                raise ValueError(self.action)
            z=z-m+g*(alt-p)*self.model.physical_units
        return z


def load(arm,seed,native):
    if arm in LONG_ARMS:
        name=arm[5:]
        src,end,_=longer.paths(name,seed)
        saved=torch.load(end,map_location="cpu")
        assert saved["step"]==2*saved["config"]["extra_steps"]
        net=longer.build(name,seed,native)
        net.load_state_dict(torch.load(src,map_location="cpu")["model"])
        return net.eval(),sha(src)
    if arm in ("simple","no_corrector"):
        return model_for(arm,seed)
    base,_,action=arm.partition("@")
    dest,last,_=paths(base,seed)
    done=torch.load(last,map_location="cpu")
    assert done["step"]==done["config"]["updates"]
    ck=torch.load(dest,map_location="cpu")
    model=Correspondence(seed,base,native.std).cuda()
    model.load_state_dict(ck["model"])
    if base=="bag" and action=="fixed":
        model=Altered(model,"drop_warp")
    elif action in ("fixed","bag"):
        model.arm=action
    elif action:
        model=Altered(model,action)
    return model.eval(),sha(dest)


@torch.inference_mode()
def evaluate(native,ds,arm,seed):
    model,digest=load(arm,seed,native)
    kind="no_corrector" if model is None else "simple"
    cases=ds.cases(400,"dev")
    assert len(cases)==24
    rows=[];parts=[];geometry=[]
    trace=[]
    def count(_,args):
        if len(trace)==0:
            assert torch.count_nonzero(args[0]).item()==0
        trace.append(int(args[1].item()))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for case in cases:
            seq=ds.load([case],400)
            h=seq[:,:,:20].contiguous();means=[];within=[]
            for t in range(0,400,20):
                trace.clear()
                measurements=[]
                if arm in (*ARMS,*POOL_ARMS):
                    def monitor(k,d,g,m):
                        mag=d.square().sum(1).sqrt()
                        measurements.append(torch.stack((mag.mean(),d[:,0].mean(),d[:,1].mean(),g.abs().mean(),
                              m.square().mean().sqrt(),(m-m.mean(2,keepdim=True)).square().mean().sqrt())))
                    model.observe=monitor
                h,_=issue(model,native,h,kind)
                assert trace==[99,66,33,0] and h.isfinite().all()
                if measurements:
                    for lag,v in zip((4,20),torch.stack(measurements).cpu().tolist()):
                        geometry.append(dict(file=case["file"],origin=case["start"],condition=case["re"],t=t,lag=lag,
                                 predicted_px=v[0],signed_x=v[1],signed_y=v[2],abs_gate=v[3],
                                 message_rms=v[4],wave_rms=v[5]))
                y=seq[:,:,20+t:40+t]
                record(rows,"dipred",seed,"dev",arm,[case],t,h,y)
                e=(h-y).double();means.append(e.mean(2));within.append((e-e.mean(2,keepdim=True)).square().mean())
            for start,end in ((1,10),(8,10),(10,20)):
                m=torch.stack(means[start:end]);center=m.mean(0)
                constant=center.square().mean();evolving=(m-center).square().mean();wave=torch.stack(within[start:end]).mean()
                parts.append(dict(seed=seed,arm=arm,file=case["file"],condition=case["re"],origin=case["start"],
                    lo=start*20+1,hi=end*20,total=float(constant+evolving+wave),constant=float(constant),evolving=float(evolving),
                    within=float(wave),change_mse=float(torch.stack(means[start-1:end]).diff(dim=0).square().mean())))
    finally:
        hook.remove()
        if isinstance(model,VelocityCorrespondence):
            model.observe=None
    stem=f"{TAG}_{arm}_{seed}"
    pd.DataFrame(rows).assign(weight_sha256=digest).to_csv(RESULTS/(stem+"_windows.csv.gz"),index=False)
    pd.DataFrame(parts).to_csv(RESULTS/(stem+"_parts.csv.gz"),index=False)
    if geometry:
        pd.DataFrame(geometry).to_csv(RESULTS/(stem+"_fields.csv.gz"),index=False)
    if "@" not in arm:
        del h,seq,means,within
        x=ds.load(cases[:1],20)[:,:,:20].contiguous()
        times=[];peaks=[]
        for rep in range(8):
            h=x
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            begin,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(10):
                h,_=issue(model,native,h,kind)
            stop.record();stop.synchronize()
            if rep:
                times.append(begin.elapsed_time(stop));peaks.append(torch.cuda.max_memory_allocated())
        params=0 if model is None else sum(t.numel() for t in model.parameters())
        pd.DataFrame([dict(arm=arm,seed=seed,h200_ms=np.median(times),peak_bytes=max(peaks),params=params,
                      param_bytes=4*params,native_calls=4*len(rows),weight_sha256=digest)]).to_csv(RESULTS/(stem+"_cost.csv"),index=False)
    print("evaluated",seed,arm,flush=True)


def summarize(seeds,extended=False):
    out=[];all_parts=[]
    for seed in seeds:
        dfs={}
        arms=("no_corrector",*LONG_ARMS) if extended else RELEASES
        for arm in arms:
            stem=f"{TAG}_{arm}_{0 if arm=='no_corrector' else seed}"
            dfs[arm]=pd.read_csv(RESULTS/(stem+"_windows.csv.gz"))
            all_parts.append(pd.read_csv(RESULTS/(stem+"_parts.csv.gz")).assign(seed=seed))
        for arm,data in dfs.items():
            refs=["long_simple" if extended else "simple"]
            if arm=="long_bag":
                refs+=["long_pool_mean","long_pool_fixed","long_pool_wave","no_corrector"]
            elif arm=="long_pool_fixed":
                refs+=["long_pool_mean","long_pool_fixed_mean","long_pool_shared","long_pool_magnitude","no_corrector"]
            if arm=="moving":
                refs+=["fixed","bag","same_frame","no_corrector"]
            elif arm=="bag":
                refs+=["no_corrector","pool_fixed","pool_mean","pool_wave"]
            elif arm=="trend":
                refs+=["no_corrector","bag","unsigned_trend","pool_mean"]
            elif arm=="pool_fixed":
                refs+=["pool_shared","pool_magnitude","pool_fixed_mean","pool_mean","no_corrector"]
            elif arm=="fixed":
                refs+=["no_corrector"]
            for ref in refs:
                z=paired(data,dfs[ref])
                for lo,hi in PERIODS:
                    files=z[(z.t>=lo-1)&(z.t<hi)].groupby(["condition","file"])[["mse","mse_ref","dc","dc_ref"]].mean()
                    by=files.groupby("condition").mean()
                    for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
                        f=files if cond=="equal_Re" else files.xs(cond)
                        gain=v.mse_ref-v.mse;mg=v.dc_ref-v.dc
                        out.append(dict(arm=arm,seed=seed,control=ref,lo=lo,hi=hi,condition=cond,mse=v.mse,
                                   ref_mse=v.mse_ref,gain_pct=100*gain/v.mse_ref,mean_pct=100*mg/v.mse_ref,
                                   wave_pct=100*(gain-mg)/v.mse_ref,better=int((f.mse<f.mse_ref).sum()),files=len(f)))
    d=pd.DataFrame(out)
    tag=TAG+"_long" if extended else TAG
    d.to_csv(RESULTS/(tag+"_summary.csv"),index=False)
    parts=pd.concat(all_parts,ignore_index=True)
    if extended:
        parts["arm"]=parts.arm.str.replace("^long_","",regex=True)
    summarize_components(parts).to_csv(RESULTS/(tag+"_components.csv"),index=False)
    print(d.query('lo==21 and hi==200 and condition=="equal_Re" and control in ["simple","long_simple"]')[["seed","arm","mse","gain_pct","wave_pct"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["score","summary"])
    p.add_argument("--extended",action="store_true")
    p.add_argument("--arms",nargs="+",choices=(*RELEASES,*LONG_ARMS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    if args.task=="score":
        native=Native();dev=Episodes("dipred","dev")
        for arm in (args.arms or (("no_corrector",*LONG_ARMS) if args.extended else RELEASES)):
            for seed in ([0] if arm=="no_corrector" else args.seeds):
                evaluate(native,dev,arm,seed)
    else:
        summarize(args.seeds,args.extended)
