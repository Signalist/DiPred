"""Compare contextual pulse ranking and physical gain regression on matched rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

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
from .local_pulse_credit import BATCH, FRAMES, MODES, R, Trajectory
from .local_pulse_credit_score import FEATURE_FLOOR, KEY, REPEATS, gains, measures, path as legacy_path, restore
from .local_pulse_ranking import ARMS, MODES_PER_CASE, TAG, ModeHead, RankedCorrector
from .matched_full_score import PERIODS, load
from .multiscale_residual_score import NativeOnly
from .parent_innovation_denoising_score import gain_difference

STEPS = 320
LEARNING_BATCH = 32
HORIZON = 400
TRAIN_SEED = 42
EVAL_SEEDS = (42,7)
PAIRS = torch.triu_indices(MODES_PER_CASE+1,MODES_PER_CASE+1,offset=1)


def bundle_path():
    return ROOT/"weights"/f"{TAG}_{TRAIN_SEED}.pt"


def grouped(seed, role):
    table,features,info = measures(seed,role)
    positions = []
    meta = []
    for ix in table.groupby(KEY,sort=False).indices.values():
        labels = table.iloc[ix].sort_values("mode")
        assert labels["mode"].tolist() == list(range(MODES_PER_CASE))
        positions.append(labels.index.to_numpy())
        meta.append(labels.iloc[0][KEY].to_dict())
    rows = np.stack(positions)
    features = features[rows]
    phys = gains(table,1.)
    unit = table.prefix_var.to_numpy()[:,None]
    rewards = {k:torch.from_numpy(y[rows]).float() for k,y in phys.items()}
    trained = torch.from_numpy((phys["joint"]/unit)[rows]).float()
    fields = pd.DataFrame(meta)
    base = table.iloc[rows[:,0]][["base_now","base_next"]].to_numpy()
    return fields,features,trained,rewards,base,info


def fitting(x,y,meta,arm,seed):
    best = y.max(dim=-1).values
    signs = .5*(y[...,0]-y[...,1])
    mean = x.mean((0,1))
    std = x.std((0,1),unbiased=False).clamp_min(FEATURE_FLOOR)
    x = ((x-mean)/std).clamp(-10,10)
    scale = best.square().mean().clamp_min(1.e-12).sqrt()
    sign_scale = signs.square().mean().clamp_min(1.e-12).sqrt()
    targets = best/scale
    direction = signs/sign_scale
    norm = torch.cat((targets,targets.new_zeros(len(x),1)),dim=1)
    diff = norm[:,PAIRS[0]]-norm[:,PAIRS[1]]
    priority = diff.abs().clamp(max=4)
    correct = diff.sign()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+7717)
    network = ModeHead(arm)
    optimizer = torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=1.e-4)
    mass = 1/(meta.groupby("file").file.transform("size")*meta.groupby("condition").file.transform("nunique"))
    plan = torch.multinomial(torch.from_numpy(mass.to_numpy()).float(),STEPS*LEARNING_BATCH,
                             replacement=True,generator=generator).reshape(STEPS,LEARNING_BATCH)
    curve=[]
    current_mode,current_sign=[],[]
    for step,index in enumerate(plan,1):
        optimizer.zero_grad(set_to_none=True)
        mode,sign = network(x[index]).unbind(dim=-1)
        if arm=="absolute":
            mode_loss=F.mse_loss(mode,targets[index])
        else:
            logits=torch.cat((mode,mode.new_zeros(len(mode),1)),dim=1)
            delta=logits[:,PAIRS[0]]-logits[:,PAIRS[1]]
            mode_loss=(priority[index]*F.softplus(-correct[index]*delta)).mean()
        sign_loss=F.mse_loss(sign,direction[index])
        (mode_loss+sign_loss).backward()
        grad=torch.nn.utils.clip_grad_norm_(network.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        current_mode.append(mode_loss.item())
        current_sign.append(sign_loss.item())
        if step%80==0:
            curve.append(dict(step=step,mode_loss=float(np.mean(current_mode)),
                              sign_loss=float(np.mean(current_sign)),last_grad=grad.item()))
            current_mode.clear()
            current_sign.clear()
    return dict(model=network.state_dict(),mean=mean,std=std,optimizer=optimizer.state_dict(),
                rng=generator.get_state(),torch_rng=torch.get_rng_state(),scale=scale,sign_scale=sign_scale,
                schedule=hashlib.sha256(plan.numpy().tobytes()).hexdigest(),steps=STEPS,
                source_cases=len(meta),source_Re=sorted(meta.condition.unique().tolist()),curve=curve,
                parameters=sum(p.numel() for p in network.parameters()))


def build(arm, state, device):
    model=ModeHead(arm).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    return model


class LegacyHead(nn.Module):
    """Use the exact previous scalar scores with the same vectorized pulse geometry."""
    def __init__(self, model):
        super().__init__()
        self.core=model

    def forward(self, x):
        values=self.core(x)
        return torch.stack((values.max(-1).values,values[...,0]-values[...,1]),dim=-1)


def vectorized_legacy(device):
    archive=torch.load(legacy_path(TRAIN_SEED),map_location="cpu")
    model,mean,std,_=restore(archive["arms"]["joint"],device)
    return LegacyHead(model).eval(),mean,std


@torch.inference_mode()
def estimate(model,x,mean,std):
    return model(((x-mean)/std).clamp(-10,10))


def outcomes(meta, labels, base, values, scope, split):
    rows = []
    slots = torch.arange(len(meta))
    for arm,q in values.items():
        best,mode = q[...,0].max(dim=1)
        active = best>0
        sign = (q[slots,mode,1]<0).long()
        rows.append(meta.assign(scope=scope,fold=split,arm=arm,
                                active=active.numpy(),mode=torch.where(active,mode,-1).numpy(),
                                sign=torch.where(active,1-2*sign,0).numpy(),
                                mse_now=base[:,0]-(labels["now"][slots,mode,sign]*active).numpy(),
                                mse_next=base[:,1]-(labels["next"][slots,mode,sign]*active).numpy(),
                                mse_joint=base.mean(1)-(labels["joint"][slots,mode,sign]*active).numpy(),
                                placement_joint=base.mean(1)-(labels["joint"].max(2).values[slots,mode]*active).numpy(),
                                mode_hit=(mode==labels["joint"].max(2).values.argmax(1)).numpy(),
                                sign_hit=(sign==labels["joint"].argmax(2)[slots,mode]).numpy()))
    return pd.concat(rows,ignore_index=True)


def offline():
    meta,x,y,labels,base,info=grouped(TRAIN_SEED,"fit")
    subsets=sorted(meta.condition.unique())
    fits,records,curves=[],[],[]
    state={}
    for i in range(REPEATS+1):
        validation=None if i==REPEATS else np.flatnonzero(meta.condition.isin(subsets[i::REPEATS]))
        train=np.arange(len(meta)) if i==REPEATS else np.flatnonzero(~meta.condition.isin(subsets[i::REPEATS]))
        scopes=[("development",grouped(seed,"dev")) for seed in EVAL_SEEDS] if i==REPEATS else [
            ("source_crossfit",(meta.iloc[validation].reset_index(drop=True),x[validation],y[validation],
                                {k:v[validation] for k,v in labels.items()},base[validation],None))]
        for arm in ARMS:
            weights=fitting(x[train],y[train],meta.iloc[train].reset_index(drop=True),arm,TRAIN_SEED+i)
            fits.append(dict(arm=arm,fold=i,**{k:weights[k] for k in
                        ("schedule","steps","source_cases","source_Re","parameters")}))
            curves.extend(dict(arm=arm,fold=i,**p) for p in weights["curve"])
            if i==REPEATS:
                state[arm]=weights
            head=build(arm,weights,"cpu")
            for scope,(target,features,_,physical,ref,_) in scopes:
                score=estimate(head,features,weights["mean"],weights["std"])
                records.append(outcomes(target,physical,ref,{arm:score},scope,i))
        if i==REPEATS:
            legacy,mean,std=vectorized_legacy("cpu")
            for scope,(target,features,_,physical,ref,_) in scopes:
                score=estimate(legacy,features,mean,std)
                zero=torch.zeros_like(score)
                best,sign=physical["joint"].max(2)
                oracle=torch.stack((best,1-2*sign),dim=2)
                records.append(outcomes(target,physical,ref,{"legacy":score,"none":zero,"oracle":oracle},scope,i))
        else:
            zero=torch.zeros((len(validation),MODES_PER_CASE,2))
            records.append(outcomes(scopes[0][1][0],scopes[0][1][3],scopes[0][1][4],{"none":zero},
                                    "source_crossfit",i))
    archive=dict(arms=state,seed=TRAIN_SEED,backbone=sha(CHECKPOINT),training=info,
                 model_code=sha(Path(__file__).with_name("local_pulse_ranking.py")),score_code=sha(Path(__file__)),
                 previous_weights=sha(legacy_path(TRAIN_SEED)))
    atomic_save(archive,bundle_path())
    table=pd.concat(records,ignore_index=True)
    table.to_csv(R/f"{TAG}_choices.csv.gz",index=False)
    pd.DataFrame(fits).to_json(R/f"{TAG}_fit_manifest.json",orient="records",indent=2)
    pd.DataFrame(curves).to_csv(R/f"{TAG}_fit_curves.csv",index=False)
    summarize_choices(table)


def summarize_choices(table):
    outcomes = []
    means = []
    for (scope,seed),rows in table.groupby(["scope","seed"]):
        for arm,d in rows.groupby("arm"):
            choices=d[d.active]
            means.append(dict(scope=scope,seed=seed,arm=arm,active_fraction=d.active.mean(),
                              best_mode_fraction=choices.mode_hit.mean(),correct_sign_fraction=choices.sign_hit.mean()))
        for metric in ("mse_now","mse_next","mse_joint","placement_joint"):
            wide=rows.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
            for arm in wide:
                if arm=="none":
                    continue
                refs=("none","absolute") if arm in ("ranked","shuffled") else ("none",)
                for control in refs:
                    r=(-wide).assign(field_energy=wide[control])
                    outcomes.append(dict(seed=seed,scope=scope,metric=metric,arm=arm,control=control,
                                         **gain_difference(r,arm,control)))
    out=pd.DataFrame(outcomes)
    pd.DataFrame(means).to_csv(R/f"{TAG}_selection.csv",index=False)
    out.to_csv(R/f"{TAG}_choices_paired.csv",index=False)
    print(out.query('scope=="development" and metric in ["mse_next","mse_joint"]').round(5).to_string(index=False),flush=True)


def deployed(native, seed):
    p=bundle_path()
    state=torch.load(p,map_location="cpu")
    assert state["score_code"]==sha(Path(__file__)) and state["backbone"]==sha(CHECKPOINT)
    assert state["model_code"]==sha(Path(__file__).with_name("local_pulse_ranking.py"))
    assert state["previous_weights"]==sha(legacy_path(TRAIN_SEED))
    parent,parent_sha,parent_size=load(native,"independent",seed)
    simple,reference,size=load(native,"matched_simple",seed)
    heads={"parent":(parent,parent_sha,parent_size),"simple":(simple,reference,size)}
    if seed==TRAIN_SEED:
        assert parent_sha==state["training"]["reference"]
    for arm,w in state["arms"].items():
        model=RankedCorrector(parent,build(arm,w,"cuda"),w["mean"].cuda(),w["std"].cuda()).eval()
        heads[arm]=(model,sha(p),parent_size+p.stat().st_size)
    legacy,mean,std=vectorized_legacy("cuda")
    heads["legacy"]=(RankedCorrector(parent,legacy,mean,std).eval(),state["previous_weights"],
                     parent_size+legacy_path(TRAIN_SEED).stat().st_size)
    return heads


@torch.inference_mode()
def natural(native,dev,seed):
    heads=deployed(native,seed)
    scored={**heads,"bare":(NativeOnly(),sha(CHECKPOINT),0)}
    cases=dev.cases(HORIZON,"dev")
    rows,info=[],[]
    with Trajectory(native) as trace:
        for arm,(model,digest,_) in scored.items():
            count=trace.calls
            for batch in groups(cases,BATCH):
                seq=dev.load(batch,HORIZON)
                h=seq[:,:,:FRAMES].contiguous()
                ctx=model.prepare(h)
                errors=[]
                for j in range(0,HORIZON,FRAMES):
                    h,_=trace.issue(model,ctx,h,j)
                    errors.append(h-seq[:,:,FRAMES+j:2*FRAMES+j])
                for i,case in enumerate(batch):
                    for lo,hi in PERIODS:
                        field=[v[i:i+1] for v in errors[(lo-1)//FRAMES:hi//FRAMES]]
                        rows.append(dict(seed=seed,arm=arm,lo=lo,hi=hi,file=case["file"],origin=case["start"],
                                         condition=case["re"],weight_sha256=digest,**components(field)))
            calls=trace.calls-count
            assert calls==len(cases)*4*(HORIZON//FRAMES)
            info.append(dict(seed=seed,arm=arm,calls=calls,horizon=HORIZON,records=len(cases),weight_sha256=digest))
    timing_rows(native,seed,heads,dev.load(cases[:1],0)).to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)
    return rows,info


def summarize_natural(table):
    out,view=[],[]
    for (seed,lo,hi),d in table.groupby(["seed","lo","hi"]):
        for arm,g in d.groupby("arm"):
            re=g.groupby(["condition","file"])[["mse","within","constant","evolving"]].mean().groupby(level=0).mean()
            for label,row in [("equal_Re",re.mean()),*re.iterrows()]:
                view.append(dict(seed=seed,arm=arm,lo=lo,hi=hi,condition=label,**row.to_dict()))
        p=d.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
        for arm in ("legacy",*ARMS):
            refs=("simple","parent","bare")+tuple(x for x in ("absolute","legacy") if x!=arm)
            for ref in refs:
                v=(-p).assign(field_energy=p[ref])
                out.append(dict(seed=seed,lo=lo,hi=hi,arm=arm,control=ref,**gain_difference(v,arm,ref)))
    summary=pd.DataFrame(out)
    pd.DataFrame(view).to_csv(R/f"{TAG}_natural_summary.csv",index=False)
    summary.to_csv(R/f"{TAG}_natural_paired.csv",index=False)
    print(summary.query('lo==21 and hi==200').round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("fit","natural"))
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.task=="fit":
        offline()
    else:
        native=Native()
        dev=Episodes("dipred","dev")
        rows,budget=[],[]
        for seed in EVAL_SEEDS:
            d,m=natural(native,dev,seed)
            rows.extend(d)
            budget.extend(m)
        table=pd.DataFrame(rows)
        table.to_csv(R/f"{TAG}_natural_files.csv.gz",index=False)
        (R/f"{TAG}_natural_budget.json").write_text(json.dumps(budget,indent=2)+"\n")
        summarize_natural(table)
