"""Fit all matched observed velocity coordinate variants with physical MSE."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from audit_window import scale
from data_band import MatchedWindows
from fit_band_state import STEPS,VALIDATION
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import Panel,records
from hidden_cache import HiddenArchive,RECORD
from matrix_coordinates import ARMS,MatrixReadout,observed_scale,prepare
from medium_matching import matched_ids,ordered_draws
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
ROLES=("mixed","measured")


def restrict(panel,indices):
    if indices is None:
        return panel
    p=panel.data
    view=dict(x=p["x"][indices],rows=p["rows"].iloc[indices].reset_index(drop=True),
              refs={k:v[indices] for k,v in p["refs"].items()})
    return Panel(panel.scope,view,panel.direct[indices],panel.initial[indices])


def payload(panel,archive,indices,scales,arm):
    view=restrict(panel,indices)
    x=view.data["x"]
    return prepare(view,archive.lookup(x),scales,arm)


@torch.inference_mode()
def predict(model, fields):
    return torch.cat([model(*p)[0].cpu() for p in zip(*(x.split(8) for x in fields))])


def fit(path,arm,items,base,y,idx,seed,held,identity,smoke=False):
    if not smoke and (path/"receipt.json").exists():
        prior=verify(path)
        assert prior["definition"]==identity and read_json(path/"order.json")==idx
        return
    torch.manual_seed(seed)
    net=MatrixReadout().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    trace,valid=[],[]
    start=perf_counter()
    for step,j in enumerate(idx,1):
        add,state,signed=net(*(v[j] for v in items))
        point=base[j]+add
        e=(point-y[j]).square()
        optimizer.zero_grad(set_to_none=True)
        (e.mean()/(.10**2)).backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),.8)
        packet=net.packet[0].weight.grad.norm()
        transition=net.transition.weight.grad.norm()
        if step==1:
            assert torch.equal(point,base[j]) and state.var()>0 and net.decode[-1].weight.grad.norm()>0
        if step==2:
            assert packet>0 and transition>0
        if step in (2,480,960):
            assert torch.equal(point[:,:,0],base[j,:,0])
        optimizer.step()
        row=(e.mean(),e[:,:,0].mean(),e[:,:,:5].mean(),e[:,:,-5:].mean(),add.square().mean(),
             signed.square().mean(),state.var(),norm,packet,transition)
        trace.append([step,*torch.stack(row).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
        if not smoke and step in VALIDATION:
            for p,x in held:
                l=(p.base().cpu()+predict(net,x)-p.data["y"].cpu()).square().mean((1,3,4))
                s=pd.DataFrame(l.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append(dict(scope=p.scope,step=step,mse=s.mean(),first=s.iloc[0],
                                  early5=s.iloc[:5].mean(),late5=s.iloc[-5:].mean()))
    assert np.isfinite(trace).all()
    if smoke:
        return
    columns=["step","mse","first","early5","late5","energy","state_energy","state_variance","gradient",
             "encoder_gradient","transition_gradient"]
    pd.DataFrame(trace,columns=columns).to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",idx)
    save_receipt(path,"receipt.json",definition=identity,arm=arm,updates=len(idx),batch_windows=8,
                 parameters=sum(p.numel() for p in net.parameters()),elapsed_s=perf_counter()-start)


def load(path,step):
    f=path/f"step{step}.pt"
    assert sha_file(f)==read_json(path/"receipt.json")["products"][f.name]
    m=MatrixReadout().cuda().eval()
    m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return m


def same_coordinate(panel,indices=None):
    p=restrict(panel,indices).data
    metadata=p["rows"].reset_index(drop=True).assign(i=range(len(p["rows"])))
    slots=metadata.pivot(index=["file","boundary"],columns="rate",values="i")
    assert not slots.isna().any().any()
    x=p["x"]
    r=torch.as_tensor(metadata.rate.to_numpy(),device=x.device)
    _,amp,vec=observed_scale(x,r)
    fast,slow=(slots[i].tolist() for i in (1,2))
    assert torch.equal(amp[fast],amp[slow])
    assert torch.equal(vec[fast],vec[slow])
    return dict(scope=panel.scope,common_samples=len(slots),minimum_scale=float(amp.min()),
                maximum_scale=float(amp.max()),maximum_anisotropy=float((amp[...,1]/amp[...,0]).max()))


def run(role,seed,arms,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    archive=HiddenArchive()
    out=ROOT/f"matrix_fit/{role}_{seed}"
    conf=out/"definition.json"
    settings=dict(code=sha_file(__file__),model=sha_file(ROOT/"matrix_coordinates.py"),protocol=sha_file(ROOT/"MATRIX_PROTOCOL.md"),
                  source=data.provenance,captured=sha_file(RECORD/"receipt.json"),role=role,seed=seed,arms=list(arms),
                  training_budget=960,objective="physical full-window MSE")
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not conf.exists():
            write(conf,settings)
        assert read_json(conf)==settings
    raw,util,parity,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,held,matches,*_=data.fold(f)
        n=len(a.data["rows"])
        selected=matched_ids(matches,n)
        ix=(selected["measured"],[j-n for j in selected["numerical"]])
        index={j:i for i,j in enumerate(selected["mixed"])}
        order=[[index[j] for j in row] for row in ordered_draws(matches,n,STEPS[-1],seed+f)[role]]
        factors=scale(f"{role}_{seed}",f)
        base=torch.cat((a.base()[ix[0]],b.base()[ix[1]]))
        truth=torch.cat((a.data["y"][ix[0]],b.data["y"][ix[1]]))
        for p,indices in (*zip((a,b),ix),*((target,None) for target in held)):
            parity.append(dict(fold=f,**same_coordinate(p,indices)))
        for arm in arms:
            train=tuple(torch.cat(t) for t in zip(*(payload(p,archive,j,factors,arm) for p,j in zip((a,b),ix))))
            checks=[] if smoke else [(p,payload(p,archive,None,factors,arm)) for p in held]
            path=out/f"{f}/{arm}"
            if not smoke:
                path.mkdir(exist_ok=True,parents=True)
            fit(path,arm,train,base,truth,order[:5] if smoke else order,seed,checks,
                None if smoke else sha_file(conf),smoke=smoke)
            if smoke:
                print("verified actual velocity frames and coordinate gradient",role,seed,f,arm,flush=True)
                continue
            fits[f"{f}/{arm}"]=sha_file(path/"receipt.json")
            for step in STEPS:
                net=load(path,step)
                for p,inputs in checks:
                    d=predict(net,inputs)
                    fixed=p.base().cpu()
                    assert not d[:,:,0].any()
                    records(raw,p,f,arm,step,seed,fixed+d)
                    signed_rows(util,p,arm,"full_delta",f,seed,step,fixed+d,d)
            print("physical matrix coordinate comparison",role,seed,f,arm,flush=True)
        if smoke:
            return
    table=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(util).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(parity).to_csv(out/"clock_covariance_parity.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(conf),fits=fits,updates=len(fits)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role",choices=ROLES,default="mixed")
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    run(a.role,a.seed,a.arms,a.smoke)
