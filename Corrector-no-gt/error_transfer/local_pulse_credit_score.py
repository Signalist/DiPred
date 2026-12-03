"""Learn to choose signed regional corrections from true present or next-window risk."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import timing_rows
from .contrast_evolution_score import components
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import (BATCH, FEATURES, FRAMES, KINDS, MODES, PULSES, R, TAG,
                                 Trajectory, samples)
from .matched_full_score import KEYS, PERIODS, load
from .multiscale_residual_score import NativeOnly
from .parent_innovation_denoising_score import gain_difference

ARMS = ("current","future","joint")
REPEATS = 5
STEPS = 320
FEATURE_FLOOR = .02
HORIZON = 400
KEY = ["role","condition","file","origin","t","seed"]
REWARD = ("now","next","joint")
ACTIONS = ("none",*ARMS,"oracle_current","oracle_future","oracle_joint")


def measures(seed, role):
    stem = f"{TAG}_{seed}_{role}"
    config = json.loads((R/f"{stem}_budget.json").read_text())
    for key in ("files.csv.gz","features.npz"):
        assert sha(R/f"{stem}_{key}") == config[key]
    assert config["seed"] == seed and config["role"] == role and config["modes"] == len(MODES)
    d = pd.read_csv(R/f"{stem}_files.csv.gz")
    with np.load(R/f"{stem}_features.npz") as file:
        x = torch.from_numpy(file["x"]).float()
    assert x.shape == (len(d),FEATURES) and d.groupby(KEY).size().eq(len(MODES)).all()
    return d,x,config


def net():
    return nn.Sequential(nn.Linear(FEATURES,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))


def gains(df, unit):
    out = {}
    for kind in ("now","next"):
        alternatives = df[[f"{kind}_plus",f"{kind}_minus"]].to_numpy()
        ref = df[f"base_{kind}"].to_numpy()[:,None]
        value = (ref-alternatives)/unit
        out[kind] = value
    out["joint"] = .5*(out["now"]+out["next"])
    return out


def fitting(data, x, idx, arm, seed):
    assert data.role.iloc[idx].eq("fit").all()
    frame = data.iloc[idx]
    xv = x[idx]
    target = {"current":"now","future":"next","joint":"joint"}[arm]
    y = torch.from_numpy(gains(frame,frame.prefix_var.to_numpy()[:,None])[target]).float()
    # Equalize conditions and records. All output directions of a case have equal mass.
    factors = frame.groupby("file").file.transform("size")*frame.groupby("condition").file.transform("nunique")
    mass = torch.from_numpy((1/factors).to_numpy()).float()
    mean, std = xv.mean(0),xv.std(0,unbiased=False).clamp_min(FEATURE_FLOOR)
    xv = ((xv-mean)/std).clamp(-10,10)
    magnitude = y.square().mean().clamp_min(1.e-12).sqrt()
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+57423)
    model = net()
    optim = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1.e-4)
    plan = torch.multinomial(mass,STEPS*64,replacement=True,generator=rng).reshape(STEPS,64)
    for batch in plan:
        optim.zero_grad(set_to_none=True)
        loss=F.mse_loss(model(xv[batch]),y[batch]/magnitude)
        loss.backward()
        optim.step()
    final = F.mse_loss(model(xv),y/magnitude).item()
    restored = dict(model=model.state_dict(),mean=mean,std=std,magnitude=magnitude,
                    plan_digest=hashlib.sha256(plan.numpy().tobytes()).hexdigest(),
                    optimizer=optim.state_dict(),rng=rng.get_state(),torch_rng=torch.get_rng_state(),
                    source_rows=len(idx),source_Re=sorted(frame.condition.unique().tolist()),
                    train_mse=float(final), steps=STEPS, seed=seed)
    return restored


def restore(package, device):
    model = net().to(device).eval().requires_grad_(False)
    model.load_state_dict(package["model"])
    return model,package["mean"].to(device),package["std"].to(device),package["magnitude"].to(device)


@torch.inference_mode()
def apply(package, x):
    model,mean,std,rms = package
    return model(((x-mean)/std).clamp(-10,10))*rms


def path(seed):
    return ROOT/"weights"/f"{TAG}_{seed}.pt"


def frame_predictions(seed):
    fit,x,info=measures(seed,"fit")
    dev,xd,idv=measures(seed,"dev")
    re = sorted(fit.condition.unique())
    sets = [("source_crossfit",np.flatnonzero(~fit.condition.isin(re[i::REPEATS])),
             np.flatnonzero(fit.condition.isin(re[i::REPEATS]))) for i in range(REPEATS)]
    prepared,results,trace = {},[],[]
    for fold,(scope,tr,te) in enumerate(sets+[("source_to_dev",np.arange(len(fit)),np.arange(len(dev)))]):
        testing = (dev,xd) if scope=="source_to_dev" else (fit,x)
        target,inputs = testing[0].iloc[te].reset_index(drop=True), testing[1][te]
        y = gains(target,target.prefix_var.to_numpy()[:,None])
        scores = dict(zip(("oracle_current","oracle_future","oracle_joint"),(y[k] for k in REWARD)))
        train_settings = []
        for arm in ARMS:
            weights = fitting(fit,x,tr,arm,seed+fold)
            scores[arm] = apply(restore(weights,"cpu"),inputs).numpy()
            train_settings.append(dict(fold=fold,scope=scope,arm=arm,source_rows=len(tr),test_rows=len(te),
                                       held_Re=sorted(target.condition.unique().tolist()),
                                       source_Re=weights["source_Re"], plan_digest=weights["plan_digest"],
                                       train_mse=weights["train_mse"],steps=STEPS))
            if scope=="source_to_dev":
                prepared[arm]=weights
        for g in train_settings[1:]:
            assert g["plan_digest"]==train_settings[0]["plan_digest"]
        trace.extend(train_settings)
        results.extend(choose(target,scores,fold,scope))
    # Source-only fits and their provenance are fixed before autonomous development scoring.
    saved = dict(seed=seed,source=info,arms=prepared,reference=info["reference"],
                 code=sha(Path(__file__)),backbone=sha(CHECKPOINT),base_probe_dev=idv["files.csv.gz"])
    atomic_save(saved,path(seed))
    pd.DataFrame(trace).to_json(R/f"{TAG}_{seed}_fit_manifest.json",orient="records",indent=2)
    return pd.DataFrame(results)


def choose(data, estimate, fold, scope):
    n=len(data)
    step=data.groupby(KEY,sort=False).indices
    base=[]
    levels=[("all",np.ones(len(MODES),dtype=bool)),
            ("wave",np.array([m[-1]!="level" for m in MODES])),
            ("level",np.array([m[-1]=="level" for m in MODES]))]
    for inds in step.values():
        assert len(inds)==len(MODES)
        subset=data.iloc[inds].sort_values("mode")
        ix=subset.index.to_numpy()
        assert (ix>=0).all() and (ix<n).all()
        first=subset.iloc[0]
        key={k:first[k] for k in KEY}
        for family,eligible in levels:
            for arm in ACTIONS:
                i,s=(-1,0)
                if arm!="none":
                    controls=estimate[arm][ix].copy()
                    controls[~eligible]=-np.inf
                    maximum=int(np.argmax(controls))
                    if controls.flat[maximum]>0.:
                        i,s=divmod(maximum,2)
                chosen=first if i<0 else subset.iloc[i]
                suffix=("plus","minus")[s]
                b=first.base_now,first.base_next
                score=b if i<0 else (chosen[f"now_{suffix}"],chosen[f"next_{suffix}"])
                base.append(dict(**key,fold=fold,scope=scope,family=family,arm=arm,mode=i,
                                 signed=0 if i<0 else (1 if s==0 else -1),
                                 mse_now=score[0],mse_next=score[1],mse_joint=.5*sum(score),
                                 base_now=b[0],base_next=b[1]))
    return base


def paired_choices(scores):
    paired, selection = [], []
    for (seed,scope,family),table in scores.groupby(["seed","scope","family"]):
        for arm,q in table.groupby("arm"):
            selection.append(dict(seed=seed,scope=scope,family=family,arm=arm,
                                  active_pct=100*q["mode"].ne(-1).mean(),
                                  same_now_next=q.query("signed!=0").eval("mse_now<base_now and mse_next<base_next").mean()))
        for metric in ("mse_now","mse_next","mse_joint"):
            p=table.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for candidate in ACTIONS[1:]:
                for control in ("none","current") if candidate in ("future","joint","oracle_joint") else ("none",):
                    rows=(-p).assign(field_energy=p[control])
                    paired.append(dict(seed=seed,scope=scope,family=family,metric=metric,candidate=candidate,
                                       control=control,**gain_difference(rows,candidate,control)))
    p=pd.DataFrame(paired)
    pd.DataFrame(selection).to_csv(R/f"{TAG}_selections.csv",index=False)
    p.to_csv(R/f"{TAG}_selection_paired.csv",index=False)
    print(p.query('scope=="source_to_dev" and family=="all"').round(4).to_string(index=False),flush=True)


def pulse_summary(seeds):
    summaries=[]
    for seed in seeds:
        for role in ("fit","dev"):
            d,_,_=measures(seed,role)
            d["joint_sign"] = (d.now_plus-d.now_minus)*(d.next_plus-d.next_minus)>0
            for (half,region,kind), z in d.groupby(["half","region","kind"]):
                levels=z.groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
                for c, v in [("equal_Re",levels.mean()),*levels.iterrows()]:
                    summaries.append(dict(seed=seed,role=role,condition=c,half=half,region=region,kind=kind,
                                           transfer_amplitude=(v.next_odd/v.input_energy)**.5,
                                           even_to_odd=(v.next_even/v.next_odd)**.5,
                                           same_improvement_sign_pct=100*v.joint_sign,
                                           now_response=v.now_odd,next_response=v.next_odd,
                                           next_gain_plus=100*(1-v.next_plus/v.base_next),
                                           next_gain_minus=100*(1-v.next_minus/v.base_next)))
    pd.DataFrame(summaries).to_csv(R/f"{TAG}_region_time_summary.csv",index=False)


class PulseCorrector(nn.Module):
    def __init__(self, model, weights):
        super().__init__()
        self.anchor=model
        head, avg, std, mag=restore(weights,"cuda")
        self.head=head
        self.register_buffer("avg",avg)
        self.register_buffer("std",std)
        self.register_buffer("mag",mag)

    def prepare(self, prefix):
        return self.anchor.prepare(prefix),prefix

    def issue(self, native, context, history, t):
        ctx,prefix=context
        raw,a,b=self.anchor.issue(native,ctx,history,t)
        if t==0:
            return raw,a,b
        delta, feature=samples(ctx,history,raw,raw+a+b,prefix,t)
        q=apply((self.head,self.avg,self.std,self.mag),feature).transpose(0,1).flatten(1)
        score,action=q.max(1)
        mode=action//2
        pulse=delta[mode,torch.arange(len(raw),device=raw.device)]
        sign=(1-2*(action%2))*(score>0)
        return raw,a,b+pulse*sign[:,None,None,None,None]


def deploy(native,seed):
    bundle=torch.load(path(seed),map_location="cpu")
    expected=sha(Path(__file__))
    assert bundle["code"]==expected and bundle["backbone"]==sha(CHECKPOINT)
    base, checksum, size=load(native,"independent",seed)
    assert checksum==bundle["reference"]
    simple,c,s=load(native,"matched_simple",seed)
    heads={"parent":(base,checksum,size),"simple":(simple,c,s)}
    for name,weights in bundle["arms"].items():
        heads[name]=(PulseCorrector(base,weights).eval(),sha(path(seed)),size+sum(
            v.numel()*v.element_size() for v in weights["model"].values()))
    return heads


@torch.inference_mode()
def natural(native, dev, seed):
    heads=deploy(native,seed)
    heads["bare"]=(NativeOnly(),sha(CHECKPOINT),0)
    attempts=[]
    case=dev.cases(HORIZON,"dev")
    with Trajectory(native) as run:
        for arm,(model,digest,_) in heads.items():
            count=run.calls
            for batch in groups(case,BATCH):
                series=dev.load(batch,HORIZON)
                history=series[:,:,:FRAMES].contiguous()
                context=model.prepare(history)
                err=[]
                for t in range(0,HORIZON,FRAMES):
                    history,_=run.issue(model,context,history,t)
                    err.append(history-series[:,:,FRAMES+t:2*FRAMES+t])
                for i,names in enumerate(batch):
                    for lo,hi in PERIODS:
                        e=[z[i:i+1] for z in err[(lo-1)//FRAMES:hi//FRAMES]]
                        attempts.append(dict(seed=seed,arm=arm,lo=lo,hi=hi,file=names["file"],
                                             condition=names["re"],origin=names["start"],weight_sha256=digest,
                                             **components(e)))
            assert run.calls-count==len(case)*4*(HORIZON//FRAMES)
    timing=timing_rows(native,seed,deploy(native,seed),dev.load(case[:1],0))
    timing.to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)
    return attempts


def summary_natural(rows):
    out,overview=[],[]
    for (seed,lo,hi),table in rows.groupby(["seed","lo","hi"]):
        for arm,d in table.groupby("arm"):
            re=d.groupby(["condition","file"])[["mse","within","constant","evolving"]].mean().groupby(level=0).mean()
            for r,v in [("equal_Re",re.mean()),*re.iterrows()]:
                overview.append(dict(seed=seed,lo=lo,hi=hi,arm=arm,condition=r,**v.to_dict()))
        p=table.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
        for arm in ARMS:
            for ref in ("bare","simple","parent",*(("current",) if arm!="current" else ())):
                v=(-p).assign(field_energy=p[ref])
                out.append(dict(seed=seed,lo=lo,hi=hi,candidate=arm,control=ref,**gain_difference(v,arm,ref)))
    pd.DataFrame(overview).to_csv(R/f"{TAG}_natural_summary.csv",index=False)
    results=pd.DataFrame(out)
    results.to_csv(R/f"{TAG}_natural_paired.csv",index=False)
    print(results.query('lo==21 and hi==200').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("fit","natural"))
    p.add_argument("--seeds",type=int,nargs="+",default=(42,))
    a=p.parse_args()
    torch.set_num_threads(1)
    start=perf_counter()
    if a.task=="fit":
        d=pd.concat([frame_predictions(seed) for seed in a.seeds],ignore_index=True)
        d.to_csv(R/f"{TAG}_selection_files.csv.gz",index=False)
        paired_choices(d)
        pulse_summary(a.seeds)
    else:
        native=Native()
        dev=Episodes("dipred","dev")
        results=[]
        for seed in a.seeds:
            results.extend(natural(native,dev,seed))
        table=pd.DataFrame(results)
        table.to_csv(R/f"{TAG}_natural_files.csv.gz",index=False)
        summary_natural(table)
    print(a.task,"completed in",round(perf_counter()-start,1),"s",flush=True)
