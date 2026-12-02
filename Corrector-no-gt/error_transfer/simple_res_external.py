"""Register and replay the frozen Simple and double-mean Correctors on prior external airfoil records."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, PROTOCOL, sha
from .contrast_evolution import release as timed_release, paths as timing
from .contrast_evolution_score import components, load as timed_load
from .data import ROOT
from .foil_archive import part
from .metrics import record
from .simple_res_correspondence_score import load
from .simple_res_dynamics import issue
from .simple_res_dynamics_score import PERIODS
from .simple_res_pool_long import paths

TAG="simple_res_external"
R=ROOT/"results"
FREEZE=R/(TAG+"_freeze.json")
ARCHIVE=R/"single_diffusion_archive.json"
PAST=R/"freeze_transport.json"
ARMS=("no_corrector","simple","pool_fixed","initial_sign","pool_magnitude")
SEEDS=(42,7)
HORIZON=400
PRIMARY=(21,200)


def registration():
    files=json.loads(ARCHIVE.read_text())["records"]
    assert [r["file"] for r in files]==json.loads(PAST.read_text())["external_names"]
    source=json.loads(PROTOCOL.read_text())["records"]
    source_names={r["file"] for rows in source.values() for r in rows}
    assert len(files)==len({r["file"] for r in files})==len({r["re"] for r in files})==16
    assert all(r["file"] not in source_names for r in files)
    assert all(r["start"]==0 and abs(r["dt"]*r["stride"]-.02)<1e-7 and
               (19+HORIZON)*r["stride"]<r["dims"][0] for r in files)
    weights={}
    frozen=json.loads((R/"simple_res_pool_historical_freeze.json").read_text())["weights"]
    previous_timing=json.loads((R/"contrast_evolution_historical_freeze.json").read_text())["weights"]
    for arm in ARMS[1:]:
        for seed in SEEDS:
            key=f"{arm}_{seed}"
            best,last,_=(timing if arm=="initial_sign" else paths)(arm,seed)
            chosen,finished=(torch.load(f,map_location="cpu") for f in (best,last))
            assert finished["step"]==960
            expected=previous_timing[key]["weight"] if arm=="initial_sign" else frozen[key]["sha256"]
            assert sha(best)==expected
            weights[key]=dict(sha256=expected,chosen_step=chosen["step"],resume_sha256=sha(last))
    return dict(arms=list(ARMS),seeds=list(SEEDS),horizon=HORIZON,primary=list(PRIMARY),
                data_use="Previously used in earlier projects and earlier DiPred studies. These records did not select the frozen weights.",
                interpolation="Existing area averaging to 32x64, 0.02 s cadence from original external registry.",
                base="Original single-trajectory four-call DiPred with zero initial sampler state.",
                inference="One observed physical prefix of 20 frames; all subsequent inputs are each arm's published frames.",
                aggregate="Mean MSE per file and nominal Re. Average over Re with equal weights. Paired bootstrap resamples the 16 Re jointly across arms and seeds.",
                contrasts=["pool_fixed vs simple primary","pool_fixed vs initial_sign independent timing contrast",
                           "pool_fixed vs pool_magnitude independent signed-amplitude comparison"],
                schedules="Previously frozen 960-step Simple, pool_fixed, and timing arms.",
                weights=weights,cases=files,archive_sha256=sha(ARCHIVE),backbone_sha256=sha(CHECKPOINT),
                files={f:sha(ROOT/f) for f in ("simple_res_external.py","simple_res_pool_forecast.py",
                    "simple_res_velocity.py","simple_res_dynamics.py","contrast_evolution.py",
                    "foil_archive.py","metrics.py","../flow.py")},bootstrap=10000,random_seed=20261202)


def freeze():
    cfg=registration()
    if FREEZE.exists():
        assert json.loads(FREEZE.read_text())==cfg
    else:
        assert not (R/(TAG+"_windows.csv.gz")).exists()
        with FREEZE.open("x") as f:f.write(json.dumps(cfg,indent=2)+"\n")
    print("frozen external comparison",sha(FREEZE),flush=True)


@torch.inference_mode()
def score():
    cfg=json.loads(FREEZE.read_text());assert cfg==registration()
    native=Native();models={}
    for arm in ARMS:
        for seed in (SEEDS if arm!="no_corrector" else (0,)):
            if arm=="initial_sign":net,digest=timed_load(arm,seed,native)
            elif arm=="no_corrector":net,digest=None,cfg["backbone_sha256"]
            else:net,digest=load("long_"+arm,seed,native)
            if net is not None:assert digest==cfg["weights"][f"{arm}_{seed}"]["sha256"]
            models[(arm,seed)]=net,digest
    trace=[];rows=[];parts=[];files=[]
    def call(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(call)
    def checksum(x):return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()
    try:
        for row in cfg["cases"]:
            prefix=part(row,0,20).contiguous();truth=part(row,20,HORIZON)
            files.append(dict(file=row["file"],prefix=checksum(prefix),future400=checksum(truth)))
            for (arm,seed),(net,digest) in models.items():
                history=prefix;state=None;errors=[]
                for t in range(0,HORIZON,20):
                    trace.clear()
                    if arm=="initial_sign":
                        history,state,_=timed_release(net,native,history,state,"initial_sign")
                    else:
                        history,_=issue(net,native,history,"no_corrector" if net is None else "simple")
                    assert trace==[99,66,33,0] and torch.isfinite(history).all()
                    y=truth[:,:,t:t+20]
                    record(rows,"airfoil_external",seed,"external",arm,[row],t,history,y)
                    rows[-1]["weight_sha256"]=digest
                    errors.append(history-y)
                for lo,hi in PERIODS:
                    k,j=(lo-1)//20,hi//20
                    v=components(errors[k:j])
                    if k>0:
                        means=torch.stack([e.mean(2) for e in errors[k-1:j]]).double()
                        v["change_error"]=float(means.diff(dim=0).square().mean())
                    parts.append(dict(file=row["file"],condition=row["re"],origin=row["start"],arm=arm,seed=seed,
                                      lo=lo,hi=hi,**v))
            print(row["file"],flush=True)
    finally:hook.remove()
    out=pd.DataFrame(rows);out.to_csv(R/(TAG+"_windows.csv.gz"),index=False)
    pd.DataFrame(parts).to_csv(R/(TAG+"_parts.csv.gz"),index=False)
    pd.DataFrame(files).to_csv(R/(TAG+"_inputs.csv"),index=False)


def summary():
    full=pd.read_csv(R/(TAG+"_parts.csv.gz"))
    assert not full.duplicated(["condition","file","origin","seed","arm","lo","hi"]).any()
    pairs=[];rows=[]
    keys=["condition","file","origin","lo","hi"]
    components_=["mse","constant","evolving","within","change_error"]
    for arm,control in (("pool_fixed","simple"),("pool_fixed","no_corrector"),
                        ("pool_fixed","initial_sign"),("pool_fixed","pool_magnitude"),("simple","no_corrector")):
        by=[]
        for seed in SEEDS:
            a=full[(full.arm==arm)&(full.seed==seed)]
            b=full[(full.arm==control)&(full.seed==(0 if control=="no_corrector" else seed))]
            z=a.merge(b[keys+components_],on=keys,suffixes=("","_ref"),validate="one_to_one")
            assert len(z)==16*len(PERIODS)
            by.append(z)
        for seed,x in ((42,by[0]),(7,by[1]),(0,pd.concat(by))):
            for (lo,hi),v in x.groupby(["lo","hi"]):
                g=v.groupby(["condition","file"])[components_+[k+"_ref" for k in components_]].mean()
                assert len(g)==16
                for cond,m in [("equal_Re",g.mean()),*g.groupby(level=0).mean().iterrows()]:
                    use=g if cond=="equal_Re" else g.xs(cond)
                    rows.append(dict(arm=arm,control=control,seed=seed,lo=lo,hi=hi,condition=cond,
                        mse=m.mse,ref_mse=m.mse_ref,gain_pct=100*(1-m.mse/m.mse_ref),
                        **{k+"_pp":100*(m[k+"_ref"]-m[k])/m.mse_ref for k in ("constant","evolving","within")},
                        change_gain_pct=100*(1-m.change_error/m.change_error_ref) if lo>1 else None,
                        better=int((use.mse<use.mse_ref).sum()),files=len(use)))
                if seed==0 and (lo,hi)==PRIMARY:
                    a=g[["mse","mse_ref"]].to_numpy()
                    rng=np.random.default_rng(20261202)
                    reps=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
                    ci=np.percentile(100*(1-reps[:,0]/reps[:,1]),[2.5,97.5])
                    pairs.append(dict(arm=arm,control=control,gain_pct=100*(1-g.mse.mean()/g.mse_ref.mean()),
                                      p025=ci[0],p975=ci[1],better=int((g.mse<g.mse_ref).sum()),files=len(g)))
    pd.DataFrame(rows).to_csv(R/(TAG+"_summary.csv"),index=False)
    frame=pd.DataFrame(pairs);frame.to_csv(R/(TAG+"_paired.csv"),index=False)
    print(frame.round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("freeze","score","summary"));a=p.parse_args()
    {"freeze":freeze,"score":score,"summary":summary}[a.task]()
