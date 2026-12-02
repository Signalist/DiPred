"""Verify the release bundle and extend the frozen external comparison to 960 physical frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .contrast_evolution import use_contrast,release
from .contrast_evolution_score import load as timing_head
from .data import ROOT
from .foil_archive import part
from .metrics import record
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue
from .simple_res_external import FREEZE,SEEDS,registration
from .simple_res_pool_forecast import Forecast

R=ROOT/"results"
TAG="simple_res_external_long"
LOCK=R/(TAG+"_freeze.json")
HORIZON=960
MAIN=(21,200)
PERIODS=((1,20),(21,40),(21,200),(161,200),(201,400),(401,600),(601,960),(1,960))
HISTORICAL="transport_external_960_s42_zero_calibrated.csv.gz"
ARCHIVED_NATIVE="singledrawzero_external_960_registered_b42_c42_s42_native.csv.gz"
ARCHIVED_INPUTS=R/"singledrawzero_external_960_registered_b42_c42_s42_digests.json"


def plan():
    spec=registration()
    assert spec==json.loads(FREEZE.read_text())
    assert all((19+HORIZON)*r["stride"]<r["dims"][0] for r in spec["cases"])
    bundles={}
    for seed in SEEDS:
        f=ROOT/"weights"/f"simple_res_pool_release_960_{seed}.pt"
        audit=json.loads((R/f"simple_res_pool_release_960_{seed}.json").read_text())
        assert audit["release_sha256"]==sha(f)
        assert audit["selected_sha256"]==spec["weights"][f"pool_fixed_{seed}"]["sha256"]
        bundles[str(seed)]=sha(f)
    reference={k:sha(R/"matched"/k) for k in (ARCHIVED_NATIVE,HISTORICAL)}
    return dict(prior_freeze=sha(FREEZE),cases=spec["cases"],horizon=HORIZON,reference_sha256=reference,
                historical_input_hashes=sha(ARCHIVED_INPUTS),bundles=bundles,periods=[list(s) for s in PERIODS],
                arms=["no_corrector","simple","pool_fixed","initial_sign","fixed_sign_same_weights","archived_complex_competitor"],
                code=sha(Path(__file__)),previous_verification_seal="1f74db107997ca93c3ba84de3e9ad80fb88bcafed45a95bf26ddaa98e97fdecf",
                verification_change="Compare both native MSE vectors in their computed float32 dtype.",protocol="Same frozen 16 cases, coefficients and optimizer choices as 400 frames.",
                perturbation="Reuse the current absolute contrast with the initial sign at fixed weights on independent and common histories.")


def freeze():
    p=plan()
    if LOCK.exists():
        assert json.loads(LOCK.read_text())==p
    else:
        with LOCK.open("x") as f:f.write(json.dumps(p,indent=2)+"\n")
    print("locked external extension",sha(LOCK),flush=True)


def digest(t):return hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def score():
    cfg=json.loads(LOCK.read_text());assert cfg==plan()
    n=Native()
    arms={(arm,seed):load("long_"+arm,seed,n)[0]
          for arm in ("simple","pool_fixed") for seed in SEEDS}
    arms.update({("initial_sign",seed):timing_head("initial_sign",seed,n)[0] for seed in SEEDS})
    arms.update({("fixed_sign_same_weights",seed):arms[("pool_fixed",seed)] for seed in SEEDS})
    arms[("no_corrector",0)]=None
    packages={s:Forecast(s) for s in SEEDS}
    expected={r["file"]:r for r in json.loads(ARCHIVED_INPUTS.read_text())}
    early=pd.read_csv(R/"simple_res_external_windows.csv.gz")
    archive=pd.read_csv(R/"matched"/ARCHIVED_NATIVE)
    trace=[];windows=[];common=[];input_rows=[]
    def count(_,args):
        if len(trace)%4==0:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=n.net.net.register_forward_pre_hook(count)
    try:
        for row in cfg["cases"]:
            prefix=part(row,0,20).contiguous();truth=part(row,20,HORIZON)
            f=row["file"];a,b=digest(prefix),digest(truth)
            assert a==expected[f]["prefix"] and b==expected[f]["target"]
            input_rows.append(dict(file=f,prefix=a,future960=b))
            for (arm,seed),model in arms.items():
                h=prefix;state=None;released=[]
                for t in range(0,HORIZON,20):
                    trace.clear();y=truth[:,:,t:t+20]
                    before=state
                    if arm in ("pool_fixed","initial_sign","fixed_sign_same_weights"):
                        mode="dynamic" if arm=="pool_fixed" else "initial_sign"
                        h,state,parts=release(model,n,h,state,mode,True)
                        if arm=="pool_fixed":
                            q,g,d=parts
                            static=use_contrast(d,before,"initial_sign")
                            alt=q+g*(static-d)
                            mse=lambda p:float((p-y).square().mean())
                            changes=lambda p:float((p.diff(dim=2)-y.diff(dim=2)).square().mean())
                            common.append(dict(file=f,condition=row["re"],seed=seed,t=t,actual=mse(q),fixed=mse(alt),
                                               actual_change=changes(q),fixed_change=changes(alt)))
                    else:h,_=issue(model,n,h,"no_corrector" if model is None else "simple")
                    assert trace==[99,66,33,0] and h.isfinite().all()
                    record(windows,"airfoil_external",seed,"external_long",arm,[row],t,h,y)
                    if arm=="pool_fixed":released.append(h)
                if arm=="pool_fixed":
                    official=packages[seed](prefix,HORIZON)
                    assert torch.equal(torch.cat(released,2),official)
            print(f,flush=True)
    finally:hook.remove()
    d=pd.DataFrame(windows)
    keys=["condition","file","origin","t"]
    old=d.query('arm=="no_corrector"').merge(archive[keys+["mse"]],on=keys,suffixes=("","_archived"),validate="one_to_one")
    assert len(old)==16*48
    old_gap=np.max(np.abs(old.mse.to_numpy(dtype=np.float32)-old.mse_archived.to_numpy(dtype=np.float32)))
    assert old_gap==0,old_gap
    keys+=["seed","arm"]
    recent=d.query('arm!="fixed_sign_same_weights" and arm!="pool_magnitude" and t<400').merge(early[keys+["mse"]],on=keys,
                suffixes=("","_previous"),validate="one_to_one")
    assert len(recent)==16*20*7
    short_gap=np.max(np.abs(recent.mse.to_numpy(dtype=np.float32)-recent.mse_previous.to_numpy(dtype=np.float32)))
    assert short_gap==0,short_gap
    d.to_csv(R/(TAG+"_windows.csv.gz"),index=False)
    pd.DataFrame(common).to_csv(R/(TAG+"_same_history.csv.gz"),index=False)
    pd.DataFrame(input_rows).to_csv(R/(TAG+"_inputs.csv"),index=False)


def summary():
    d=pd.read_csv(R/(TAG+"_windows.csv.gz"))
    a=pd.read_csv(R/"matched"/HISTORICAL).assign(arm="archived_complex_competitor",seed=0)
    common=pd.read_csv(R/(TAG+"_same_history.csv.gz"))
    keys=["condition","file","origin","t"]
    cols=["mse","dc"]
    periods=[];stats=[];effects=[]
    for arm in ("simple","no_corrector","initial_sign","fixed_sign_same_weights","archived_complex_competitor"):
        cohort=[]
        for s in SEEDS:
            seed=0 if arm in ("no_corrector","archived_complex_competitor") else s
            baseline=a if arm=="archived_complex_competitor" else d
            x=d.query('seed==@s and arm=="pool_fixed"')
            y=baseline.query('seed==@seed and arm==@arm')
            all_=x.merge(y[keys+cols],on=keys,suffixes=("","_ref"),validate="one_to_one")
            assert len(all_)==16*48
            cohort.append(all_)
        for seed,x in ((42,cohort[0]),(7,cohort[1]),(0,pd.concat(cohort))):
            for lo,hi in PERIODS:
                p=x[(x.t>=lo-1)&(x.t<hi)]
                per=p.groupby(["condition","file"])[cols+[c+"_ref" for c in cols]].mean()
                assert len(per)==16
                for cond,v in [("equal_Re",per.mean()),*per.groupby(level=0).mean().iterrows()]:
                    f=per if cond=="equal_Re" else per.xs(cond)
                    gain=v.mse_ref-v.mse;level=v.dc_ref-v.dc
                    periods.append(dict(seed=seed,control=arm,lo=lo,hi=hi,condition=cond,mse=v.mse,ref_mse=v.mse_ref,
                      gain_pct=100*gain/v.mse_ref,mean_pp=100*level/v.mse_ref,wave_pp=100*(gain-level)/v.mse_ref,
                      better=int((f.mse<f.mse_ref).sum()),files=len(f)))
                if seed==0:
                    rng=np.random.default_rng(20261202);values=per[["mse","mse_ref"]].to_numpy()
                    b=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
                    l,h=np.percentile(100*(1-b[:,0]/b[:,1]),[2.5,97.5]);v=per.mean()
                    stats.append(dict(control=arm,lo=lo,hi=hi,gain_pct=100*(1-v.mse/v.mse_ref),lo_pct=l,hi_pct=h,
                                      better=int((per.mse<per.mse_ref).sum()),files=len(per)))
    for s in (*SEEDS,0):
        a=common if s==0 else common[common.seed==s]
        for lo,hi in PERIODS:
            b=a[(a.t>=lo-1)&(a.t<hi)].groupby(["condition","file"]).mean(numeric_only=True)
            for cond,v in [("equal_Re",b.mean()),*b.groupby(level=0).mean().iterrows()]:
                effects.append(dict(seed=s,lo=lo,hi=hi,condition=cond,gain_pct=100*(1-v.actual/v.fixed),
                                    change_gain_pct=100*(1-v.actual_change/v.fixed_change)))
    for z,label in ((periods,"summary"),(stats,"paired"),(effects,"same_history_summary")):
        pd.DataFrame(z).to_csv(R/f"{TAG}_{label}.csv",index=False)
    print(pd.DataFrame(stats).query("hi in [200,960] and lo in [1,21]").round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["freeze","score","summary"]);a=p.parse_args()
    {"freeze":freeze,"score":score,"summary":summary}[a.task]()
