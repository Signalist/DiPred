"""Replay sign selectors on private histories; isolate reversing a direction from shrinking it."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .data import ROOT,Episodes
from .metrics import record
from .direction_trust import ARMS,Trust,files
from .direction_trust_data import TAG,observe
from .direction_trust_joint import paths,release
from .residual_change_data import expand
from .simple_res_correspondence import Correspondence
from .simple_res_correspondence_score import load
from .simple_res_dynamics_score import PERIODS
from .contrast_evolution_score import components

R=ROOT/"results"


def load_policy(kind,arm,seed,native):
    if kind=="joint":
        selected=paths(arm,seed)[0]
        model=Correspondence(seed,"pool_fixed",native.std).cuda()
        model.load_state_dict(torch.load(selected,map_location="cpu")["model"])
        return model.eval(),None,sha(selected)
    pool,_=load("long_pool_fixed",seed,native)
    selected=files(arm,seed,8)[0]
    net=Trust(arm).to(device="cuda",memory_format=torch.channels_last_3d)
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"])
    return pool.eval(),net.eval(),sha(selected)


def step(pool,gate,native,h,previous,arm,mode):
    if gate is None:
        return release(pool,native,h,previous,arm,mode)
    q,d,m,x=observe(pool,native,h,previous)
    s=expand(gate(x))
    if mode=="positive":s=s.abs()
    if mode=="current":s=torch.ones_like(s)
    return (q+(s-1.)*m).contiguous(),d,(q,s,m)


def score_path(kind,arm,seed,mode,extra,what):
    cohort="extra" if extra else "dev"
    return R/f"{TAG}_{kind}_{arm}_{seed}_{mode}_{cohort}_{what}.csv.gz"


@torch.inference_mode()
def score(native,ds,kind,arm,seed,mode,extra):
    pool,gate,digest=load_policy(kind,arm,seed,native)
    H=200 if extra else 400
    cases=[dict(r,start=s) for r in ds.rows for s in (100,300,500)] if extra else ds.cases(400,"dev")
    window=[];parts=[];stats=[];trace=[]
    def called(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        for r in cases:
            seq=ds.load([r],H);h=seq[:,:,:20].contiguous();prev=None;errors=[]
            for t in range(0,H,20):
                trace.clear()
                h,prev,(q,s,m)=step(pool,gate,native,h,prev,arm,mode)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                record(window,"dipred",seed,"dev",arm,[r],t,h,y)
                e=h-y;errors.append(e)
                pos=q+(s.abs()-1)*m
                stats.append(dict(file=r["file"],origin=r["start"],condition=r["re"],t=t,
                    mse=float(e.square().mean()),positive_mse=float((pos-y).square().mean()),
                    unaltered_mse=float((q-y).square().mean()),power=float(m.square().mean()),
                    reverse_power=float(((s<0)*m.square()).mean()),mean_abs_factor=float((s.abs()*m.square()).mean())))
            for lo,hi in PERIODS:
                if hi<=H:
                    vals=components(errors[(lo-1)//20:hi//20])
                    parts.append(dict(file=r["file"],origin=r["start"],condition=r["re"],lo=lo,hi=hi,**vals))
    finally:
        hook.remove()
    for name,rows in (("windows",window),("parts",parts),("directions",stats)):
        pd.DataFrame(rows).assign(weight_sha256=digest).to_csv(score_path(kind,arm,seed,mode,extra,name),index=False)
    print(kind,arm,seed,mode,"extra" if extra else "dev",flush=True)


def summarize(extra):
    rows=[];signs=[]
    for seed in (42,7):
        refs={}
        if extra:
            for arm in ("simple","pool_fixed"):
                refs[arm]=pd.read_csv(R/f"simple_res_pool_origins_long_{arm}_{seed}.csv.gz").query('lo==21 and hi==200')
            # The archived extra-origin release stores one mean per period.
        else:
            for arm in ("simple","pool_fixed"):
                refs[arm]=pd.read_csv(R/f"simple_res_correspondence_long_{arm}_{seed}_windows.csv.gz")
        for kind in ("frozen","joint"):
            for arm in ARMS:
                for mode in (("trained","positive","current") if arm=="signed" else ("trained",)):
                    label=f"{kind}_{arm}_{mode}"
                    refs[label]=pd.read_csv(score_path(kind,arm,seed,mode,extra,"parts" if extra else "windows"))
                    s=pd.read_csv(score_path(kind,arm,seed,mode,extra,"directions")).query("20<=t<200")
                    n=["mse","positive_mse","unaltered_mse","power","reverse_power","mean_abs_factor"]
                    f=s.groupby(["condition","file"])[n].mean();g=f.groupby(level=0).mean()
                    for cond,v in [("equal_Re",g.mean()),*g.iterrows()]:
                        signs.append(dict(seed=seed,arm=label,condition=cond,power_reversed_pct=100*v.reverse_power/v.power,
                               mean_magnitude_ratio=v.mean_abs_factor/v.power,
                               same_input_sign_gain_pct=100*(1-v.mse/v.positive_mse),
                               same_input_total_gain_pct=100*(1-v.mse/v.unaltered_mse)))
        for kind in ("frozen","joint"):
            arm=f"{kind}_signed_trained"
            comparisons=[(arm,x) for x in ("simple","pool_fixed",f"{kind}_amplitude_trained",f"{kind}_signed_positive",f"{kind}_signed_current")]
            comparisons.extend([(f"{kind}_amplitude_trained","pool_fixed"),(f"{kind}_amplitude_trained","simple")])
            for a,b in comparisons:
                for lo,hi in ([(21,200)] if extra else PERIODS):
                    def fileset(d):
                        z=d[(d.lo==lo)&(d.hi==hi)] if extra else d[(d.t>=lo-1)&(d.t<hi)]
                        return z.groupby(["condition","file"]).mse.mean()
                    f=pd.concat([fileset(refs[a]).rename("candidate"),fileset(refs[b]).rename("ref")],axis=1)
                    assert len(f)==12 and not f.isna().any().any()
                    by=f.groupby(level=0).mean()
                    for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
                        g=f if cond=="equal_Re" else f.xs(cond)
                        rows.append(dict(arm=a,control=b,seed=seed,condition=cond,lo=lo,hi=hi,mse=v.candidate,
                            ref_mse=v.ref,gain_pct=100*(1-v.candidate/v.ref),better=int((g.candidate<g.ref).sum()),files=len(g)))
    cohort="extra" if extra else "dev"
    pd.DataFrame(rows).to_csv(R/f"{TAG}_{cohort}_summary.csv",index=False)
    pd.DataFrame(signs).to_csv(R/f"{TAG}_{cohort}_decisions.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["score","summary"]);p.add_argument("--extra",action="store_true")
    p.add_argument("--kinds",nargs="+",choices=("frozen","joint"),default=["frozen","joint"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    a=p.parse_args()
    if a.task=="summary":summarize(a.extra)
    else:
        native=Native();ds=Episodes("dipred","dev")
        for kind in a.kinds:
            for seed in a.seeds:
                for arm in ARMS:
                    for mode in (("trained","positive","current") if arm=="signed" else ("trained",)):
                        score(native,ds,kind,arm,seed,mode,a.extra)
