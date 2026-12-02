"""Freeze the chosen 960-update comparison and replay it on the already-studied test files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha,records
from .data import Episodes,ROOT
from .metrics import record
from .simple_res_correspondence_score import PERIODS,load
from .simple_res_dynamics import issue
from .simple_res_pool_long import paths

TAG="simple_res_pool_historical"
FREEZE=ROOT/"results"/(TAG+"_freeze.json")
ARMS=("simple","pool_fixed","pool_fixed_mean","pool_shared","pool_magnitude")
SEEDS=(42,7)


def expected():
    locks={}
    for seed in SEEDS:
        for arm in ARMS:
            dest,end,_=paths(arm,seed)
            c=torch.load(end,map_location="cpu");chosen=torch.load(dest,map_location="cpu")
            assert c["step"]==960 and chosen["config"]==c["config"] and np.isclose(chosen["validation"]["primary"],c["best"])
            locks[f"{arm}_{seed}"]=dict(sha256=sha(dest),step=chosen["step"],
                                           dev_primary=chosen["validation"]["primary"])
    return dict(candidate="pool_fixed",control="simple",diagnostics=list(ARMS[2:]),other_control="no_corrector",
                split="historical_test_previously_used_in_older_studies",origins=[0,400],horizon=400,
                primary=[21,200],weights=locks,primary_aggregation="windows and origins within file, files within Re, equal Re",
                backbone_sha256=sha(CHECKPOINT),source=sha(Path(__file__)),
                implementation_sha256={name:sha(ROOT/name) for name in (
                    "simple_res_velocity.py","simple_res_dynamics.py","simple_res_correspondence.py",
                    "simple_res_pool_long.py","simple_res_correspondence_score.py","simple_res_pool_forecast.py",
                    "metrics.py","data.py","../flow.py")})


def freeze():
    spec=expected()
    if FREEZE.exists():
        assert json.loads(FREEZE.read_text())==spec
    else:
        assert not list((ROOT/"results").glob(TAG+"*_windows.csv.gz"))
        FREEZE.write_text(json.dumps(spec,indent=2)+"\n")
    print("frozen",sha(FREEZE),flush=True)


@torch.inference_mode()
def score():
    spec=json.loads(FREEZE.read_text())
    assert expected()==spec
    native=Native(); ds=Episodes("dipred","test")
    cases=ds.cases(400,"test")
    assert len(cases)==24 and set(r["start"] for r in cases)=={0,400} and len({r["file"] for r in cases})==12
    train=records("train")
    dev=records("development")
    assert not {r["file"] for r in cases}&{r["file"] for r in train+dev}
    rows=[]
    trace=[]
    def called(_,args):
        if not trace:
            assert not torch.count_nonzero(args[0])
        trace.append(int(args[1].item()))
    hook=native.net.net.register_forward_pre_hook(called)
    try:
        for arm in ("no_corrector",*ARMS):
            for seed in ((0,) if arm=="no_corrector" else SEEDS):
                if arm=="no_corrector":
                    model,digest=None,"native"
                else:
                    model,digest=load("long_"+arm,seed,native)
                    assert digest==spec["weights"][f"{arm}_{seed}"]["sha256"]
                for r in cases:
                    seq=ds.load([r],400);h=seq[:,:,:20].contiguous()
                    for t in range(0,400,20):
                        trace.clear()
                        h,_=issue(model,native,h,"simple" if model is not None else "no_corrector")
                        assert trace==[99,66,33,0] and h.isfinite().all()
                        record(rows,"dipred",seed,"historical_test",arm,[r],t,h,seq[:,:,20+t:40+t])
                        rows[-1]["weight_sha256"]=digest
                print("historical",arm,seed,flush=True)
    finally:
        hook.remove()
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/"results"/(TAG+"_windows.csv.gz"),index=False)
    out=[]
    key=["file","condition","origin","t"]
    for seed in SEEDS:
        for arm in ("no_corrector",*ARMS):
            q=d[(d.arm==arm)&(d.seed==(0 if arm=="no_corrector" else seed))]
            refs=["simple"]
            if arm=="pool_fixed":refs.extend(("pool_fixed_mean","pool_shared","pool_magnitude","no_corrector"))
            for ref in refs:
                b=d[(d.arm==ref)&(d.seed==(0 if ref=="no_corrector" else seed))]
                z=q.merge(b[key+["mse","dc"]],on=key,suffixes=("","_ref"),validate="one_to_one")
                assert len(z)==len(q)==len(b)==480
                for lo,hi in PERIODS:
                    f=z[(z.t>=lo-1)&(z.t<hi)].groupby(["condition","file"])[["mse","dc","mse_ref","dc_ref"]].mean()
                    g=f.groupby("condition").mean()
                    for re,v in [("equal_Re",g.mean()),*g.iterrows()]:
                        files=f if re=="equal_Re" else f.xs(re)
                        gain=v.mse_ref-v.mse;mg=v.dc_ref-v.dc
                        out.append(dict(seed=seed,arm=arm,control=ref,lo=lo,hi=hi,condition=re,mse=v.mse,
                               control_mse=v.mse_ref,gain_pct=100*gain/v.mse_ref,mean_pct=100*mg/v.mse_ref,
                               wave_pct=100*(gain-mg)/v.mse_ref,better=int((files.mse<files.mse_ref).sum()),files=len(files)))
    tab=pd.DataFrame(out)
    tab.to_csv(ROOT/"results"/(TAG+"_summary.csv"),index=False)
    print(tab.query('lo==21 and hi==200 and condition=="equal_Re" and arm=="pool_fixed"').to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("freeze","score"))
    if p.parse_args().task=="freeze":
        freeze()
    else:
        score()
