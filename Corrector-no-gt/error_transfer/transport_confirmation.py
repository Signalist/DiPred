"""Register and replay dynamic residual layers on fixed DiPred and calibrated-Corrector records."""
import argparse
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
import torch

from flow import fields
from .components import components
from .data import ROOT, groups
from .foil_archive import part
from .foil_receipt import key, local
from .metrics import record
from .phase_increment_state import PhaseForecast,asset as phase_asset
from .probability_transport import asset
from .single_confirmation import ARCHIVE, SEAL as PREVIOUS, digest, verify as verify_previous
from .single_forecast import Forecast
from .single_summary import SPANS
from .stacked_transport import Stacked
from wake_audit.evaluate import configure

SEAL=ROOT/"results/freeze_transport.json"
VARIANTS=("paired","empirical","relabel","diagonal","smooth","reset","initial_only","within_only","boundary_only","other_draws")
ACTIONS=("minus","energy","plus_early","plus_clear")
PHASE_MODES=("ordered","standing","opposite_rotation","reset","initial_only")
PHASE_ACTIONS=("signed","minus","energy","early","mean_only","wave_only")


def route(arm):
    if arm.startswith("phase_"):
        detail=arm[len("phase_"):]
        return ("phase_ordered",detail) if detail in PHASE_ACTIONS else (arm,"full")
    return ("paired",arm) if arm in ACTIONS else (arm,"plus")


def evaluations():
    full=["calibrated","strong",*VARIANTS,*ACTIONS,*["phase_"+m for m in (*PHASE_MODES,*PHASE_ACTIONS)]]
    replicates=["calibrated","paired","empirical","relabel","diagonal","phase_ordered","phase_standing","phase_reset"]
    return [dict(panel="naca",h=400,seed=42,noise=None,arms=full),
            dict(panel="naca",h=840,seed=42,noise=None,arms=["calibrated","strong","paired","empirical","relabel","initial_only","plus_early","phase_ordered","phase_standing","phase_reset","phase_early"]),
            dict(panel="naca",h=400,seed=7,noise=None,arms=replicates),
            *[dict(panel="naca",h=200,seed=42,noise=k,arms=replicates) for k in (137,761)],
            dict(panel="external",h=960,seed=42,noise=None,arms=full),
            dict(panel="external",h=200,seed=7,noise=None,arms=replicates)]


def seal():
    prior=verify_previous()
    paths=[PREVIOUS,ROOT/"results/probability_feedback_audit.json",ROOT/"results/probability_probe_paired.csv",
           ROOT/"results/transport_development.csv",ROOT/"results/cost/probability_transport.csv",
           ROOT/"results/phase_increment_invariants.json",ROOT/"weights/paired_source_error_geometry.pt"]
    for repeat in (872,1907):
        for name in ("joint_probe","joint_window_response"):
            paths.append(ROOT/"weights"/f"{name}_k8_n{repeat}.pt")
    for f in ("probability_transport","stacked_transport","joint_diffusion_probe","joint_window_response","source_error_geometry",
              "probability_audit","probability_forecast","phase_increment_state","phase_invariants","transport_development","transport_confirmation","vorticity_defect","observed_transport"):
        paths.append(ROOT/(f+".py"))
    for mode in VARIANTS:
        paths.append(asset(mode,42))
    for mode in ("paired","empirical","relabel","diagonal"):
        paths.append(asset(mode,7))
    for s,modes in ((42,PHASE_MODES),(7,("ordered","standing","reset"))):
        for mode in modes:paths.append(phase_asset(mode,s))
    hashes=dict(prior["sha256"])
    for p in paths:hashes[key(p)]=digest(p)
    cfg=dict(base="Unchanged ordered speed-and-lead Corrector seed 42; zero-start native DiPred unless explicitly repeated with Gaussian noise.",
             choices="Compare two predeclared directional residual layers: fixed diffusion member-response geometry and the same architecture with measured source-error geometry. Both use weights trained on the preceding strong Corrector and transferred intact to the fixed calibrated base. The directly refitted stacked module did not improve the development primary. Also test a distinct oscillatory signed-increment state. It estimates frequencies from the measured prefix and recurrently rebases on published fields. Freeze all three before target access.",
             claims="A diffusion-specific claim requires superiority to source-error, smooth, relabeled and diagonal kernels. A cross-window state claim also requires comparisons to resetting, clearing the learned state and the first-update-only control. For oscillatory propagation, compare temporal rotation, the retrained standing-wave and reset models, reversed rotation and first-update-only. Report all candidates regardless of outcome.",
             primary_span=[21,200],secondary_spans=SPANS,convention="Positive percentage means lower MSE. Average origins in each file, files in each Re, then equal Re. Preserve per-file effects; bootstrap physical groups, never windows.",
             original_files=prior["original_files"],external_names=prior["external_files"],history=prior["history"],
             evaluations=evaluations(),sha256=hashes)
    with SEAL.open("x") as f:json.dump(cfg,f,indent=2,sort_keys=True);f.write("\n")
    print("sealed",len(hashes),"artifacts",flush=True)


def verify():
    v=json.loads(SEAL.read_text())
    for name,expected in v["sha256"].items():
        if digest(local(name))!=expected:raise ValueError("changed frozen artifact "+name)
    return v


def label(e):
    noise="zero" if e["noise"] is None else f"noise{e['noise']}"
    return f"transport_{e['panel']}_{e['h']}_s{e['seed']}_{noise}"


def cases(cfg,e):
    if e["panel"]=="external":
        return json.loads(ARCHIVE.read_text())["records"]
    return [dict(r,start=s) for r in cfg["original_files"] for s in (0,400) if 20+s+max(e["h"],400)<=r["frames"]]


def result(tag,arm):
    return ROOT/"results/matched"/f"{tag}_{arm}.csv.gz"


def check_df(df,rows,arm,e):
    pairs={(r["file"],r["start"]) for r in rows}
    if (set(df.arm)!={arm} or len(df)!=len(pairs)*e["h"]//20 or set(zip(df.file,df.origin))!=pairs or
        df.duplicated(["file","origin","t"]).any() or not (df.groupby(["file","origin"]).t.apply(lambda x:set(x)==set(range(0,e["h"],20)))).all()
        or not np.isfinite(df[[f"e{i+1}" for i in range(20)]].to_numpy()).all()):
        raise ValueError((label(e),arm,"missing or nonfinite rows"))


@torch.inference_mode()
def replay(cfg,panel):
    basis=torch.load(ROOT/"weights/gain_bank_dipred.pt",map_location="cuda")["basis"][:,:2].contiguous()
    for e in cfg["evaluations"]:
        if e["panel"]!=panel:continue
        tag,h=label(e),e["h"]
        rows=cases(cfg,e)
        pending=[]
        for arm in e["arms"]:
            path=result(tag,arm)
            if path.exists():check_df(pd.read_csv(path),rows,arm,e)
            else:pending.append(arm)
        if not pending:continue
        models={}
        for arm in pending:
            mode,action=route(arm)
            if mode not in models:
                models[mode]=(Forecast("corrected" if mode=="calibrated" else "strong",42) if mode in ("calibrated","strong")
                              else PhaseForecast(mode[6:],e["seed"]) if mode.startswith("phase_") else Stacked(mode,e["seed"],trained=False,base_seed=42))
        out={a:[] for a in pending}
        hashes=[]
        for batch in groups(rows,1 if panel=="external" else 4):
            x=part(batch[0],0,20) if panel=="external" else fields(batch,0,20)
            predictions={}
            for arm in pending:
                mode,action=route(arm)
                model=models[mode]
                if mode in ("calibrated","strong"):
                    v=model(x,h,e["noise"],batch)
                    predictions[arm]=(v,None)
                else:
                    previous=[]
                    def publish(t,history,v,p):previous.append(p)
                    v=model.forecast(x,h,batch,e["noise"],action,publish)
                    predictions[arm]=(v,torch.cat(previous,2))
            y=part(batch[0],20,h) if panel=="external" else fields(batch,20,h)
            for r,a,b in zip(batch,x,y):
                sha=lambda v:hashlib.sha256(v.contiguous().cpu().numpy().tobytes()).hexdigest()
                hashes.append(dict(file=r["file"],origin=r["start"],prefix=sha(a),target=sha(b)))
            for arm,(v,p) in predictions.items():
                for t in range(0,h,20):
                    cur=v[:,:,t:t+20]
                    target=y[:,:,t:t+20]
                    record(out[arm],"single_diffusion",e["seed"],panel,arm,batch,t,cur,target)
                    info=components(x,target,cur,basis,y[:,:,t-1] if t else x[:,:,-1],v[:,:,t-1] if t else x[:,:,-1])
                    for j,(row,component) in enumerate(zip(out[arm][-len(batch):],info)):
                        row.update(component)
                        if p is not None:
                            old=p[j,:,t:t+20]
                            d=cur[j]-old
                            row.update(signed_work=float((d*(target[j]-old)).mean()),increment_energy=float(d.square().mean()))
            print(tag,"scored",len(batch),batch[0]["file"],flush=True)
        for arm,values in out.items():
            df=pd.DataFrame(values)
            check_df(df,rows,arm,e)
            dest=result(tag,arm)
            tmp=dest.with_suffix(".part.gz")
            df.to_csv(tmp,index=False);tmp.replace(dest)
        (ROOT/"results"/f"{tag}_digests.json").write_text(json.dumps(hashes,indent=2)+"\n")


def summarize(cfg):
    out=[]
    files=[]
    for e in cfg["evaluations"]:
        tag=label(e)
        for arm in e["arms"]:
            d=pd.read_csv(result(tag,arm))
            for lo,hi in SPANS:
                if hi>e["h"]:continue
                group=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file","origin"]).mean(numeric_only=True)
                group=group.groupby(["condition","file"]).mean().reset_index()
                keep=["condition","file","mse","dc","pred_ac","truth_ac","cross_ac","plane_radius","plane_angle","outside_plane","high_k_mse","jump_mse"]
                files.append(group[keep].assign(cohort=tag,arm=arm,lo=lo,hi=hi))
    f=pd.concat(files,ignore_index=True)
    for (tag,lo,hi),g in f.groupby(["cohort","lo","hi"]):
        groups=g.groupby(["arm","condition"]).mean(numeric_only=True)
        fm=g.pivot(index=["condition","file"],columns="arm",values="mse")
        if fm.isna().any().any():raise ValueError(tag)
        n=fm.index.get_level_values("condition").nunique()
        picks=(np.array(list(itertools.product(range(n),repeat=n))) if n<=6 else np.random.default_rng(722109).integers(n,size=(20000,n)))
        for primary in ("paired","empirical","phase_ordered"):
            a=groups.loc[primary]
            for ref in fm.columns:
                if ref==primary:continue
                b=groups.loc[ref]
                assert a.index.equals(b.index)
                ra=a.mse.to_numpy();rb=b.mse.to_numpy()
                gains=100*(1-ra[picks].mean(1)/rb[picks].mean(1))
                delta=(b-a).mean()
                out.append(dict(cohort=tag,lo=lo,hi=hi,primary=primary,reference=ref,pred_mse=ra.mean(),ref_mse=rb.mean(),
                                gain_pct=100*(1-ra.mean()/rb.mean()),lo95=np.quantile(gains,.025),hi95=np.quantile(gains,.975),
                                file_wins=(fm[primary]<fm[ref]).sum(),files=len(fm),condition_wins=(ra<rb).sum(),conditions=n,
                                reduction_dc=delta.dc,reduction_ac=delta.mse-delta.dc,radius=delta.plane_radius,angle=delta.plane_angle))
    f.to_csv(ROOT/"results/transport_confirmation_files.csv.gz",index=False)
    pd.DataFrame(out).to_csv(ROOT/"results/transport_confirmation_effects.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("seal","verify","naca","external","summary"))
    a=p.parse_args()
    configure("cuda")
    if a.task=="seal":seal()
    elif a.task=="verify":print("verified",len(verify()["sha256"]),"files")
    elif a.task=="summary":summarize(verify())
    else:replay(verify(),a.task)
