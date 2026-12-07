"""Match terminal readout errors at real physical times shared by two cadences."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from audit_window import scale
from crosslead_hidden import HiddenCrosslead
from data_band import MatchedWindows
from fit_band_state import STEPS,VALIDATION
from fit_hidden import load,prediction,signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD
from medium_matching import matched_ids,ordered_draws
from paired_training import current_fields
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
ARMS=("clock_ordinary","clock_matched","clock_wrong")
ROLES=("measured","mixed")
CLOCK_WEIGHT=.75


def frame_parity(panel, use=None):
    p=panel.data
    table=p["rows"].reset_index(drop=True).assign(i=range(len(p["rows"])))
    if use is not None:
        table=table.iloc[use]
    slots=table.pivot(index=["file","boundary"],columns="rate",values="i")
    assert not slots.isna().any().any()
    r1,r2=(slots[r].tolist() for r in (1,2))
    assert torch.equal(p["x"][r1,:,1::2],p["x"][r2,:,-10:])
    assert torch.equal(p["y"][r1,:,1::2],p["y"][r2,:,:10])
    return len(slots)


def source_order(matching,n,used,seed,role):
    batches=ordered_draws(matching,n,STEPS[-1],seed)[role]
    local={v:i for i,v in enumerate(used)}
    wrong=[]
    for sample in batches:
        types=np.array(sample[::2])<n
        other=np.full(4,-1,dtype=int)
        for tag in np.unique(types):
            same=np.flatnonzero(types==tag)
            assert len(same)>=2
            other[same]=np.roll(same,1)
        assert not (other==np.arange(4)).any() and (types[other]==types).all()
        wrong.append(other.tolist())
    return [[local[i] for i in row] for row in batches],wrong


def clock_risk(err, wrong, arm):
    paired=err.unflatten(0,(4,2))
    left=paired[:,0,:,1::2]
    right=paired[:,1,:,:10]
    if arm=="clock_wrong":
        right=right[wrong]
    overlap=((left-right)*.5).square().mean()
    ordinary=err.square().mean()
    total=ordinary if arm=="clock_ordinary" else ordinary+CLOCK_WEIGHT*overlap
    return total,ordinary,overlap


def fit(path,arm,x,base,truth,orders,permutations,seed,anchor,evals):
    if (path/"receipt.json").exists():
        note=verify(path)
        assert note["definition"]==anchor and read_json(path/"order.json")==orders
        return
    torch.manual_seed(seed)
    model=HiddenCrosslead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    train_stats,held=[],[]
    start=perf_counter()
    for j,(batch,wrong) in enumerate(zip(orders,permutations),1):
        correction,state,signal=model(*(t[batch] for t in x))
        y=base[batch]+correction
        error=y-truth[batch]
        loss,mse,matched=clock_risk(error,wrong,arm)
        optimizer.zero_grad(set_to_none=True)
        (loss/(.10**2)).backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.8)
        h_grad=model.packet[0].weight.grad.norm()
        t_grad=model.transition.weight.grad.norm()
        if j==1:
            assert torch.equal(y,base[batch]) and state.var()>0 and model.decode[-1].weight.grad.norm()>0
        if j==2:
            assert h_grad>0 and t_grad>0
        if j in (2,480,960):
            assert torch.equal(y[:,:,0],base[batch,:,0])
            assert torch.equal(truth[batch][::2,:,1::2],truth[batch][1::2,:,:10])
        optimizer.step()
        keep=(loss,mse,matched,error[:,:,0].square().mean(),error[:,:,:5].square().mean(),
              error[:,:,-5:].square().mean(),correction.square().mean(),
              signal.square().mean(),state.var(),grad,h_grad,t_grad)
        train_stats.append([j,*torch.stack(keep).detach().cpu().tolist()])
        if j in STEPS:
            torch.save(model.state_dict(),path/f"step{j}.pt")
        if j in VALIDATION:
            for p,q in evals:
                risk=(p.base().cpu()+prediction(model,q,arm)[0]-p.data["y"].cpu()).square().mean((1,3,4))
                s=pd.DataFrame(risk.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                held.append(dict(scope=p.scope,step=j,mse=s.mean(),first=s.iloc[0],
                                 early5=s.iloc[:5].mean(),late5=s.iloc[-5:].mean()))
    assert np.isfinite(train_stats).all()
    names=["step","objective","mse","common_half_difference_mse","first","early5","late5","energy","state_energy",
           "state_variance","gradient","encoder_gradient","update_gradient"]
    pd.DataFrame(train_stats,columns=names).to_csv(path/"train.csv",index=False)
    pd.DataFrame(held).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",orders)
    write(path/"wrong_clock_partners.json",permutations)
    save_receipt(path,"receipt.json",definition=anchor,arm=arm,updates=len(orders),batch_windows=8,
                 parameters=sum(p.numel() for p in model.parameters()),elapsed_s=perf_counter()-start)


def run(role,seed):
    torch.backends.cuda.matmul.allow_tf32=False
    source=MatchedWindows()
    archive=HiddenArchive()
    output=ROOT/f"clock_fit/{role}_{seed}"
    output.mkdir(exist_ok=True,parents=True)
    spec=output/"definition.json"
    conf=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CLOCK_PROTOCOL.md"),source=source.provenance,
              packet_cache=sha_file(RECORD/"receipt.json"),role=role,seed=seed,arms=list(ARMS),updates=960,
              shared_times_s=[.04*j for j in range(1,11)],pair_weight=CLOCK_WEIGHT,
              actual_prediction_requires_other_view=False)
    if not spec.exists():
        write(spec,conf)
    assert read_json(spec)==conf
    raw,signed,confirmation,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,pairs,*_=source.fold(f)
        n=len(a.data["rows"])
        chosen=matched_ids(pairs,n)
        ix=(chosen["measured"],[j-n for j in chosen["numerical"]])
        for panel,j in (*zip((a,b),ix),*((p,None) for p in targets)):
            count=frame_parity(panel,j)
            confirmation.append(dict(fold=f,scope=panel.scope,common_target_times=10,
                                     common_already_observed_times=10,exact_shared_origins=count))
        orders,wrong=source_order(pairs,n,chosen["mixed"],seed+f,role)
        moments=scale(f"{role}_{seed}",f)
        x=tuple(torch.cat(a0) for a0 in zip(*(current_fields(p,archive,ix0,moments) for p,ix0 in zip((a,b),ix))))
        base=torch.cat((a.base()[ix[0]],b.base()[ix[1]]))
        y=torch.cat((a.data["y"][ix[0]],b.data["y"][ix[1]]))
        held=[(p,current_fields(p,archive,None,moments)) for p in targets]
        for arm in ARMS:
            tag=f"{f}/{arm}"
            point=output/tag
            point.mkdir(exist_ok=True,parents=True)
            fit(point,arm,x,base,y,orders,wrong,seed,sha_file(spec),held)
            fits[tag]=sha_file(point/"receipt.json")
            for step in STEPS:
                model=load(point,step)
                for p,inputs in held:
                    d,_,_=prediction(model,inputs,arm)
                    origin=p.base().cpu()
                    assert not d[:,:,0].any()
                    records(raw,p,f,arm,step,seed,origin+d)
                    signed_rows(signed,p,arm,"full_delta",f,seed,step,origin+d,d)
            print("physical-clock contrast",role,seed,f,arm,flush=True)
    table=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(output/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(output/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(confirmation).to_csv(output/"exact_common_times.csv",index=False)
    save_receipt(output,"receipt.json",definition=sha_file(spec),fits=fits,updates=len(fits)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--role",choices=ROLES,default="mixed")
    arg.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    options=arg.parse_args()
    run(options.role,options.seed)
