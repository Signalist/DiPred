"""Fit and evaluate original-separated residual state arms with actual frozen centers."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from blend_data import HERE, OUT as ISSUED, load_issued
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, save, trusted
from kinematics_data import digest
from blend_state_model import ARMS, BASE, StateReader, build

OUT=HERE/"fit"
SEEDS=(42,7,109)
STEPS=(240,480)
AXES=(1,2,3,4)


def draws(rows,train,seed):
    eligible=rows.iloc[train]
    domains={d:[v.index.to_numpy() for _,v in p.groupby("file")] for d,p in eligible.groupby("domain")}
    assert len(domains)==4 and min(len(x) for x in domains.values())>=2
    rng=np.random.default_rng(seed)
    schedule=[]
    for _ in range(STEPS[-1]):
        ids=[]
        for cases in domains.values():
            ids.extend(int(rng.choice(cases[j])) for j in rng.choice(len(cases),2,replace=False))
        schedule.append(ids)
    return np.asarray(schedule)


def constants(rows,b,target,train):
    idx=torch.as_tensor(train,device=target.device)
    x=(target[idx]-b.centre[idx]).square().mean(AXES)
    r=rows.iloc[train].assign(risk=x.cpu().numpy())
    value=r.groupby(["domain","file"]).risk.mean().groupby(level=0).mean()
    assert (value>0).all()
    loss=target.new_tensor(rows.domain.map(value).to_numpy())
    assert loss.isfinite().all()
    return loss,value.to_dict()


def fit_one(folder,p,target,weights,schedule,arm,seed,definition):
    if (folder/"receipt.json").is_file():
        old=trusted(folder,"train.csv")
        assert old["definition"]==definition and old["steps"]==len(schedule)
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model=StateReader(p.full.shape[1]).cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    begin=perf_counter()
    trace=[]
    for step,j in enumerate(schedule,1):
        ids=torch.as_tensor(j,device=target.device)
        pred,a,d=model(p,ids,arm)
        y=target[ids]
        e=(pred-y).square().mean((1,3,4))
        loss=(e.mean(1)/weights[ids]).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        decoder=model.mix[-1].weight.grad.norm()
        query=model.query[0].weight.grad.norm()
        if step==1:
            assert torch.equal(pred,p.centre[ids]) and decoder>0
        if step==2:
            assert query>0
        optim.step()
        trace.append([step,perf_counter()-begin,*torch.stack((loss,e.mean(),e[:,0].mean(),e[:,:5].mean(),
                     e[:,-5:].mean(),a.square().mean(),d.square().mean(),grad,decoder,query)).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    keys=("step","seconds","weighted_mse","mse","first","early5","late5","along_energy","outside_energy",
          "gradient","decoder_gradient","query_gradient")
    t=pd.DataFrame(trace,columns=keys)
    assert np.isfinite(t.to_numpy()).all()
    t.to_csv(folder/"train.csv",index=False)
    save(folder,definition=definition,seed=seed,steps=len(schedule),arm=arm,parameters=sum(f.numel() for f in model.parameters()),
         new_native_denoises=0,new_confirmation_opened=0)


@torch.inference_mode()
def score_one(raw,actions,rows,p,target,group,arm,stage,seed,folder=None):
    idx=torch.as_tensor(group,device=target.device)
    c=p.centre[idx]
    truth=target[idx]
    if folder is not None:
        file=f"step{stage}.pt"
        trusted(folder,file)
        net=StateReader(p.full.shape[1]).cuda().eval()
        net.load_state_dict(torch.load(folder/file,map_location="cpu",weights_only=True))
        chunks=[net(p,j,arm) for j in idx.split(16)]
        prediction,along,outside=(torch.cat(v) for v in zip(*chunks))
        dot=(along*outside).mean((1,3,4))
        magnitude=(along.square().mean((1,3,4))*outside.square().mean((1,3,4))).sqrt()
        assert bool((dot.abs()<=2e-8+8e-6*magnitude).all())
        e=truth-c
        da=(2*e*along-along.square()).mean(AXES)
        db=(2*e*outside-outside.square()).mean(AXES)
        change=(e.square()-(truth-prediction).square()).mean(AXES)
        torch.testing.assert_close(da+db,change,rtol=4e-4,atol=8e-8)
        fields=dict(along_energy=along.square().mean(AXES),outside_energy=outside.square().mean(AXES),
                    along_utility=da,outside_utility=db,total_utility=change)
        actions.append(rows.iloc[group][["domain","panel","file","rate","origin","fold","input_sha256"]].assign(
            checkpoint=stage,arm=arm,seed=seed,**{k:v.cpu().numpy() for k,v in fields.items()}))
    else:
        prediction={BASE:c,"history":p.history[idx],"native_staged":p.native[idx]}[arm]
    output_rows(raw,rows.iloc[group],arm,stage,seed,prediction.cpu(),truth.cpu(),c.cpu())


def fixed_weights(raw,group,rows):
    h,n,y=(raw[k][group] for k in ("h","n","y"))
    d=n-h
    dot=((y-h)*d).mean((1,3,4)).double().numpy()
    energy=d.square().mean((1,3,4)).double().numpy()
    source=rows.iloc[group]
    balanced=1/source.groupby(["domain","file"]).file.transform("size").to_numpy(dtype=np.float64)
    w=balanced/np.asarray(source.groupby("domain").file.transform("nunique"),dtype=np.float64)
    a=(w[:,None]*dot).sum(0)
    b=(w[:,None]*energy).sum(0)
    return float(np.clip(a.sum()/b.sum(),0.,1.)),np.clip(a/np.maximum(b,1e-20),0.,1.)


def simple_fixed(raw,rows,p,target,held,alpha,seed,output,stage):
    idx=torch.as_tensor(held,device=target.device)
    for arm,amount in (("source_constant",alpha[0]),("source_lead",alpha[1])):
        a=torch.as_tensor(amount,dtype=target.dtype,device=target.device).flatten()[None,None,:,None,None]
        prediction=p.history[idx]+a*p.axis[idx]
        output_rows(output,rows.iloc[held],arm,stage,seed,prediction.cpu(),target[idx].cpu(),p.centre[idx].cpu())
    for arm in ("native","direct","simple"):
        if arm in raw:
            output_rows(output,rows.iloc[held],arm,stage,seed,raw[arm][held],target[idx].cpu(),p.centre[idx].cpu())


def run_seed(seed, rows, raw, stamp, arms, external):
    GPU=build(raw)
    target=raw["y"].cuda()
    folder=OUT/str(seed)
    folder.mkdir(exist_ok=True)
    selections=list(range(4)) if external is None else ["deployment"]
    for fold in selections:
        place=folder/str(fold)
        place.mkdir(exist_ok=True)
        dev=fold=="deployment"
        train=np.flatnonzero(rows.fold.ne(fold)) if not dev else np.arange(len(rows))
        schedule=draws(rows,train,seed)
        assert not rows.fold.iloc[schedule.flatten()].eq(fold).any()
        weights,scales=constants(rows,GPU,target,train)
        a= fixed_weights(raw,train,rows)
        pd.DataFrame(dict(step=np.repeat(np.arange(1,len(schedule)+1),schedule.shape[1]),
                          source_index=schedule.flatten())).to_csv(place/"draws.csv.gz",index=False,compression=GZIP)
        definition=place/"definition.json"
        write(definition,dict(code=digest(Path(__file__)),model_code=digest(HERE/"blend_state_model.py"),protocol=digest(HERE/"PROTOCOL.md"),
                              input_stamp=stamp,fold=fold,seed=seed,draw=digest(place/"draws.csv.gz"),loss_scales=scales,
                              source_constant=a[0],source_lead=a[1].tolist()))
        if dev:
            erows,eraw,estamp=external
            expected=build(eraw)
            y=eraw["y"].cuda()
            selected=np.arange(len(erows))
        else:
            erows,eraw,estamp=rows,raw,stamp
            expected,y=GPU,target
            selected=np.flatnonzero(rows.fold.eq(fold))
        output, actions, fitted=[],[],{}
        for arm in arms:
            point=place/arm
            fit_one(point,GPU,target,weights,schedule,arm,seed,digest(definition))
            fitted[arm]=digest(point/"receipt.json")
            for stage in STEPS:
                score_one(output,actions,erows,expected,y,selected,arm,stage,seed,point)
            print(seed,fold,arm,"complete",flush=True)
        for stage in STEPS:
            for arm in (BASE,"history","native_staged"):
                score_one(output,actions,erows,expected,y,selected,arm,stage,seed)
            simple_fixed(eraw,erows,expected,y,selected,a,seed,output,stage)
        rows_out=pd.DataFrame(output)
        assert rows_out.groupby(["arm","input_sha256","checkpoint","panel"]).lead.nunique().eq(20).all()
        rows_out.to_csv(place/"physical_leads.csv.gz",index=False,compression=GZIP)
        pd.concat(actions,ignore_index=True).to_csv(place/"actions.csv.gz",index=False,compression=GZIP)
        save(place,fit_definition=digest(definition),fits=fitted,seed=seed,fold=fold,updates=len(arms)*len(schedule),
             evaluated_stamp=estamp,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",choices=SEEDS,type=int,default=[42])
    cli.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    cli.add_argument("--deployment",action="store_true")
    opts=cli.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    rows,raw,stamp=load_issued("source")
    ext=load_issued("development") if opts.deployment else None
    for seed in opts.seeds:
        run_seed(seed,rows,raw,stamp,opts.arms,ext)
