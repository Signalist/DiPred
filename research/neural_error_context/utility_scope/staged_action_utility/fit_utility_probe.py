"""Calibrate signed action utility with disjoint core, fit and held-out originals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from audit_coverage import write
from build_action_folds import ARMS, BANDS, HERE, KEYS, OUT as ACTIONS
from fit_dynamic import setup
from fit_local_transition import projection
from fit_phase import GZIP, output_rows, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

OUT = HERE/"probe"
N_STEPS = 240
WIDTH = 24
COMMON = (
    "obs_v","obs_move","action_rms","action_dynamic","base_velocity","native_delta","d_native","d_motion","initial",
    *[f"support_rms{k}" for k in range(4)]
)
METRICS = ["mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr"]


def input_array(rows, arm):
    extra=rows[[f"{arm}_{k}" for k in range(4)]].to_numpy() if arm!="common" else (
        rows[[f"support_rms{k}" for k in range(4)]].to_numpy()*rows.action_rms.to_numpy()[:,None]
    )
    return np.concatenate((rows[list(COMMON)].to_numpy(),extra,np.eye(len(BANDS))[rows.band.to_numpy()]),axis=1).astype(np.float32)


def weights(rows):
    # Keep each recorded modality equally represented, then each original
    # equally represented within its modality.
    count=rows.groupby(["domain","file"]).file.transform("size")
    diversity=rows.groupby("domain").file.transform("nunique")
    value=torch.from_numpy((1/(count*diversity)).to_numpy(dtype=np.float32))
    return value/value.sum()


def fitted_prior(rows, test, value):
    mean=rows.groupby(["domain","file","band"])[value].mean().groupby(level=[0,2]).mean().groupby(level=1).mean()
    return test.band.map(mean).to_numpy()


def train_one(train,test,arm,location,seed):
    x,z=(torch.from_numpy(input_array(r,arm)) for r in (train,test))
    center=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(1e-5)
    x,z=(((a-center)/scale).asinh() for a in (x,z))
    w=weights(train)
    truth=torch.from_numpy(train.direction_target.to_numpy(dtype=np.float32))
    moments=train.groupby("band").direction_target.agg(["mean","std"])
    mu=torch.from_numpy(train.band.map(moments["mean"]).to_numpy(dtype=np.float32))
    std=torch.from_numpy(train.band.map(moments["std"]).to_numpy(dtype=np.float32)).clamp_min(1e-6)
    target=(truth-mu)/std
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.shape[1],WIDTH),nn.SiLU(),nn.Linear(WIDTH,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optim=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.03)
    history=[]
    for step in range(1,N_STEPS+1):
        out=model(x).flatten()
        loss=((out-target).square()*w).sum()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        gradient=nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        history.append((step,loss.item(),gradient.item()))
    pd.DataFrame(history,columns=("step","source_sq_error","gradient")).to_csv(location/"train.csv",index=False)
    torch.save(dict(state_dict=model.state_dict(),input_center=center,input_scale=scale,
                    target_band_mean=moments["mean"].to_list(),target_band_std=moments["std"].to_list()),
               location/"readout.pt")
    save(location,steps=N_STEPS,parameters=sum(q.numel() for q in model.parameters()),matched=arm,
         new_native_denoises=0,new_confirmation_opened=0)
    with torch.no_grad():
        estimate=model(z).flatten().numpy()
    return estimate*test.band.map(moments["std"]).to_numpy()+test.band.map(moments["mean"]).to_numpy()


def coeff(estimate,test):
    denom=np.sqrt(test.energy.to_numpy()).clip(min=1e-9*test.obs_scale.to_numpy())
    return np.clip(estimate*test.obs_scale.to_numpy()/denom,0,1)


def realized(values, tag, test, bank, frames, terms, recast=False):
    by=test.assign(coefficient=values)
    selector=by.pivot(index="input_sha256",columns="band",values="coefficient").loc[bank["input_sha256"]]
    series=torch.zeros((len(selector),20),dtype=bank["action"].dtype)
    for i,(a,b) in enumerate(BANDS):
        series[:,a:b]=torch.as_tensor(selector.iloc[:,i].to_numpy(),dtype=series.dtype)[:,None]
    action=bank["action"]*series[:,None,:,None,None]
    if recast:
        action[:,:,1:]=projection(action[:,:,1:],bank["difference"][:,:,1:])
    assert not action[:,:,0].count_nonzero()
    b=bank["base"]
    y=bank["truth"]
    base_rows=test[test.band.eq(0)].set_index("input_sha256").loc[bank["input_sha256"]].reset_index()[[*KEYS,"scope"]]
    output_rows(frames,base_rows,tag,480,42,b+action,y,b)
    for k,(lo,hi) in enumerate(BANDS):
        g=test[test.band.eq(k)].set_index("input_sha256").loc[bank["input_sha256"]].reset_index()
        target=y[:,:,lo:hi]-b[:,:,lo:hi]
        delta=action[:,:,lo:hi]
        reduce=(1,2,3,4)
        u=(target-delta).square().mean(reduce)
        s=target.square().mean(reduce)
        alignment=(2*target*delta).mean(reduce)
        energy=delta.square().mean(reduce)
        torch.testing.assert_close(u,s-alignment+energy,rtol=2e-4,atol=3e-8)
        terms.append(g[[*KEYS,"scope","band"]].assign(arm=tag,coefficient=selector.iloc[:,k].to_numpy(),
                          mse=u.numpy(),base=s.numpy(),twice_alignment=alignment.numpy(),energy=energy.numpy()))


def held_bank(d, available, test):
    trusted(d,"physical_fields.pt")
    value=torch.load(d/"physical_fields.pt",map_location="cpu",weights_only=True)
    assert test.input_sha256.nunique()==len(available)
    assert len(set(value["input_sha256"]))==len(value["input_sha256"])
    keys=pd.Index(value["input_sha256"])
    idx=list(np.flatnonzero(keys.isin(available)))
    book={k:v[idx] if torch.is_tensor(v) else [v[i] for i in idx] for k,v in value.items()}
    assert set(book["input_sha256"])==available
    return book


def validate(core,trainfold,testfold,records,folder,seed):
    selected=ACTIONS/str(core)
    trusted(selected,"moments.csv.gz")
    start=records[(records.fold.eq(core))&records.source_fold.eq(trainfold)].copy()
    score=records[(records.fold.eq(core))&records.source_fold.eq(testfold)].copy()
    assert len(start) and len(score) and set(start.file).isdisjoint(score.file)
    assert start.groupby("file").source_fold.nunique().eq(1).all()
    n_id=set(score.input_sha256)
    bank=held_bank(selected,n_id,score)
    score["scope"]=f"core{core}_fit{trainfold}_hold{testfold}"
    folder.mkdir(exist_ok=True)
    tag=folder/"definition.json"
    write(tag,dict(code=digest(Path(__file__)),core=digest(selected/"receipt.json"),target_hold=testfold,
                    cal_fit=trainfold,core_fit=core,seed=seed,source_n=start.input_sha256.nunique(),target_n=len(n_id)))
    p,d,n = [],[],[]
    ones=np.ones(len(score))
    prior=fitted_prior(start,score,"direction_target")
    n.append(score[[*KEYS,"scope","band","direction_target","energy","base"]].assign(arm="constant_alignment",estimate=prior))
    realized(ones,"original_action",score,bank,p,d)
    realized(np.zeros_like(ones),"issued_scalar",score,bank,p,d)
    for arm in ARMS:
        to=folder/arm
        to.mkdir(exist_ok=True)
        estimate=train_one(start,score,arm,to,seed)
        n.append(score[[*KEYS,"scope","band","direction_target","energy","base"]].assign(arm=arm,estimate=estimate))
        realized(coeff(estimate,score),arm,score,bank,p,d)
        realized(coeff(estimate,score),f"{arm}_projected",score,bank,p,d,recast=True)
    source= (start.groupby(["domain","file","band"])[["alignment","energy"]].mean()
             .groupby(level=[0,2]).mean().groupby(level=1).mean())
    static=score.band.map((source.alignment/source.energy).clip(0,1))
    realized(static,"source_static",score,bank,p,d)
    realized(static,"source_static_projected",score,bank,p,d,recast=True)
    truth_coeff=coeff(score.direction_target.to_numpy(),score)
    realized(truth_coeff,"offline_truth_cap",score,bank,p,d)
    eval_rows=pd.DataFrame(p)
    eval_rows.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(d,ignore_index=True).to_csv(folder/"held_action_terms.csv.gz",index=False,compression=GZIP)
    pd.concat(n,ignore_index=True).to_csv(folder/"held_signed_alignment.csv.gz",index=False,compression=GZIP)
    save(folder,definition=digest(tag),core=core,calibration=trainfold,held=testfold,updates=len(ARMS)*N_STEPS,
         new_native_denoises=0,new_confirmation_opened=0)
    print(core,trainfold,testfold,len(n_id),"fully held-out cases",flush=True)


def aggregate(folder):
    metrics,detailed,estim=[],[],[]
    involved={}
    for core in range(3):
        for test in range(3):
            if test==core:
                continue
            d=folder/f"core{core}_test{test}"
            for file,list_ in (("physical_leads.csv.gz",metrics),("held_action_terms.csv.gz",detailed),("held_signed_alignment.csv.gz",estim)):
                trusted(d,file)
                list_.append(pd.read_csv(d/file,low_memory=False))
            involved[d.name]=digest(d/"receipt.json")
    raw,terms,est=(pd.concat(t,ignore_index=True) for t in (metrics,detailed,estim))
    assert raw.groupby(["input_sha256","arm","lead"]).size().eq(2).all()
    q=points(raw)
    axes=["domain","panel","arm","file"]
    risk=q.groupby(axes)[METRICS].mean()
    risk.to_csv(folder/"files.csv.gz",compression=GZIP)
    risk.groupby(level=axes[:3]).mean().reset_index().to_csv(folder/"absolute.csv",index=False)
    terms.groupby([*axes,"band"])[["mse","base","twice_alignment","energy","coefficient"]].mean().to_csv(
        folder/"file_bands.csv.gz",compression=GZIP)
    est=est.assign(alignment_sq=lambda z:(z.estimate-z.direction_target)**2,match_sign=lambda z:(z.estimate*z.direction_target)>=0)
    stats=est.groupby([*axes,"band"])[["alignment_sq","match_sign"]].mean().reset_index()
    stats.to_csv(folder/"alignment_files.csv.gz",index=False,compression=GZIP)
    group=["domain","panel","band","arm"]
    summary=stats.groupby(group)[["alignment_sq","match_sign"]].mean().reset_index()
    summary.to_csv(folder/"alignment_summary.csv",index=False)
    # Pair each original before aggregating; do not treat the two rotations or
    # several starts of the same original as distinct statistical observations.
    rng,results=np.random.default_rng(62093),[]
    for (domain,panel),subset in risk.groupby(level=axes[:2]):
        p=subset.droplevel(axes[:2])
        refs=("issued_scalar","original_action","source_static","source_static_projected","common","motion","shifted",
              "common_projected","motion_projected","shifted_projected")
        for name in ("signed","signed_projected","source_static","original_action","offline_truth_cap"):
            a=p.xs(name,level="arm")
            for old in refs if name in ("signed","signed_projected") else ("issued_scalar",):
                b=p.xs(old,level="arm")
                assert a.index.equals(b.index)
                for m in METRICS[:-1]:
                    w=pairs(a,b,m,rng)
                    if w:
                        results.append(dict(domain=domain,panel=panel,arm=name,reference=old,metric=m,**w))
    result=pd.DataFrame(results)
    result.to_csv(folder/"paired.csv",index=False)
    save(folder,code=digest(Path(__file__)),rotations=involved,updates=len(involved)*len(ARMS)*N_STEPS,
         strict_three_role_split=True,new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('reference=="issued_scalar" and metric in ["mse","lag1"]')[
        ["domain","panel","arm","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,default=42)
    args=cli.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    from build_relative_source import OUT as FOLD_MANIFEST

    trusted(FOLD_MANIFEST,"folds.csv.gz")
    trusted(ACTIONS,"moments.csv.gz")
    roster=pd.read_csv(FOLD_MANIFEST/"folds.csv.gz")[[*KEYS[:2],"file","input_sha256","fold"]].rename(columns={"fold":"source_fold"})
    table=pd.read_csv(ACTIONS/"moments.csv.gz",low_memory=False).merge(roster,on=["domain","panel","file","input_sha256"],validate="many_to_one")
    assert table.fold.ne(table.source_fold).all()
    for core in range(3):
        for hidden in (j for j in range(3) if j!=core):
            calibrate=3-core-hidden
            validate(core,calibrate,hidden,table,OUT/f"core{core}_test{hidden}",args.seed)
    aggregate(OUT)
