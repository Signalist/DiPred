"""Distinguish a signed time-contrast at initialization from updates on every release."""
import argparse

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import ROOT, Episodes
from .metrics import record
from .contrast_evolution import ACTIONS, TRAIN_ARMS, TAG, paths, use_contrast, release
from .simple_res_correspondence import Correspondence
from .simple_res_pool_long import paths as pool_paths
from .simple_res_dynamics_score import PERIODS

RESULT=ROOT/"results"


def load(arm,seed,native):
    ck,end,_=pool_paths("pool_fixed",seed) if arm=="dynamic" else paths(arm,seed)
    assert torch.load(end,map_location="cpu")["step"]==960
    net=Correspondence(seed,"pool_fixed",native.std).cuda()
    net.load_state_dict(torch.load(ck,map_location="cpu")["model"])
    return net.eval(),sha(ck)


def components(errors):
    # Every row is a physical 20-frame field on the same trajectory.
    err=torch.stack(errors,0).double()
    mu=err.mean(3,keepdim=True)
    center=mu.mean(0,keepdim=True)
    return dict(mse=float(err.square().mean()),constant=float(center.square().mean()),
                evolving=float((mu-center).square().mean()),within=float((err-mu).square().mean()))


@torch.inference_mode()
def score(native,ds,arm,seed,mode,extra):
    net,digest=load(arm,seed,native)
    windows=[];blocks=[];signs=[]
    horizon=200 if extra else 400
    cases=([dict(r,start=o) for r in ds.rows for o in (100,300,500)] if extra else ds.cases(400,"dev"))
    trace=[]
    def called(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    handle=native.net.net.register_forward_pre_hook(called)
    try:
        for r in cases:
            seq=ds.load([r],horizon);h=seq[:,:,:20].contiguous();state=None
            errors={"issued":[]}
            for t in range(0,horizon,20):
                before=state
                trace.clear()
                h,state,(q,g,d)=release(net,native,h,state,mode,True)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                record(windows,"dipred",seed,"dev",arm,[r],t,h,y)
                errors["issued"].append(h-y)
                if arm=="dynamic" and mode=="dynamic":
                    for other in ACTIONS[1:]:
                        delta=use_contrast(d,before,other)-d
                        errors.setdefault(other,[]).append(q+g*delta-y)
                    if before is not None:
                        for name,earlier in zip(("initial","previous"),before):
                            flip=(d>=0)!=(earlier>=0)
                            signs.append(dict(seed=seed,file=r["file"],condition=r["re"],origin=r["start"],t=t,reference=name,
                                changed_fraction=float(flip.float().mean()),energy=float(d.square().mean()),
                                changed_energy=float((d.square()*flip).mean())))
            for source,z in errors.items():
                for lo,hi in PERIODS:
                    if hi>horizon:continue
                    first,last=(lo-1)//20,hi//20
                    info=components(z[first:last])
                    assert np.isclose(info["mse"],info["constant"]+info["evolving"]+info["within"],rtol=2e-10)
                    if first>=1:
                        means=torch.stack([err.mean(2) for err in z[first-1:last]]).double()
                        info["window_change"]=float(means.diff(dim=0).square().mean())
                    blocks.append(dict(arm=arm,mode=mode,source=source,file=r["file"],condition=r["re"],origin=r["start"],
                                       seed=seed,lo=lo,hi=hi,**info))
    finally:
        handle.remove()
    name=f"{TAG}_{'extra' if extra else 'dev'}_{arm}_{mode}_{seed}"
    pd.DataFrame(windows).assign(weight_sha256=digest).to_csv(RESULT/(name+"_windows.csv.gz"),index=False)
    pd.DataFrame(blocks).to_csv(RESULT/(name+"_parts.csv.gz"),index=False)
    if signs:pd.DataFrame(signs).to_csv(RESULT/(name+"_directions.csv.gz"),index=False)
    print("contrast scored",name,flush=True)


def summarize(extra=False):
    cohort="extra" if extra else "dev"
    rows=[]
    for seed in (42,7):
        base=pd.read_csv(RESULT/f"{TAG}_{cohort}_dynamic_dynamic_{seed}_parts.csv.gz")
        primary=base[base.source=="issued"]
        keys=["file","condition","origin","lo","hi"]
        fields=["mse","constant","evolving","within","window_change"]
        contrasts=[]
        for control in ACTIONS[1:]:
            contrasts.append(("same_inputs",control,base[base.source==control]))
            s=pd.read_csv(RESULT/f"{TAG}_{cohort}_dynamic_{control}_{seed}_parts.csv.gz")
            contrasts.append(("fixed_weights",control,s))
        for control in TRAIN_ARMS:
            s=pd.read_csv(RESULT/f"{TAG}_{cohort}_{control}_{control}_{seed}_parts.csv.gz")
            contrasts.append(("retrained",control,s))
        for kind,control,s in contrasts:
            joined=primary[keys+fields].merge(s[keys+fields],on=keys,validate="one_to_one",suffixes=("","_ref"))
            assert len(joined)==len(s)==len(primary)
            for (lo,hi),period in joined.groupby(["lo","hi"]):
                nums=fields+[v+"_ref" for v in fields]
                f=period.groupby(["condition","file"])[nums].mean()
                g=f.groupby("condition").mean()
                for re,v in [("equal_Re",g.mean()),*g.iterrows()]:
                    by=f if re=="equal_Re" else f.xs(re)
                    row=dict(seed=seed,kind=kind,control=control,lo=lo,hi=hi,condition=re,
                             candidate_mse=v.mse,control_mse=v.mse_ref,better=int((by.mse<by.mse_ref).sum()),files=len(by))
                    for k in fields[:4]:
                        row[k+"_pp"]=100*(v[k+"_ref"]-v[k])/v.mse_ref
                    if lo>1:row["change_error_gain_pct"]=100*(1-v.window_change/v.window_change_ref)
                    rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv(RESULT/f"{TAG}_{cohort}_summary.csv",index=False)
    print(out.query('condition=="equal_Re" and lo==21 and hi==200 and kind=="retrained"')[
        ["seed","control","mse_pp","constant_pp","evolving_pp","within_pp","change_error_gain_pct","better"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["score","summary"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7])
    p.add_argument("--arms",nargs="+",choices=("dynamic",*TRAIN_ARMS),default=("dynamic",*TRAIN_ARMS))
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    if a.task=="summary":
        summarize(a.extra)
    else:
        native=Native();ds=Episodes("dipred","dev")
        for seed in a.seeds:
            for arm in a.arms:
                for mode in (ACTIONS if arm=="dynamic" else [arm]):
                    score(native,ds,arm,seed,mode,a.extra)
