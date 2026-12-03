"""Test whether the preceding coefficient level provides information beyond released history."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .moving_patch_state import MovingPatchState, paths
from .parent_innovation_denoising_score import gain_difference
from .patch_signed_change import coefficients, starts
from .rebased_patch_state import LAG
from .train_signed_field import R, load, partitions

TAG="boundary_coefficient_observability"
ARMS=("current","level","trend","misplaced")
GROUP=4


@torch.inference_mode()
def collect(native,model,ds,cases):
    samples,features,targets=[],{k:[] for k in ARMS},[]
    basis=model.basis.double().view(1,1,32,4)
    with Trajectory(native) as trace:
        for rows in groups(cases,GROUP):
            seq=ds.load(rows,200)
            prefix=seq[:,:,:20].contiguous()
            previous=None
            history=prefix
            for t in range(0,200,20):
                issued,raw=trace.issue(model,None,history,t)
                actual=seq[:,:,t+20:t+40]
                coord=lambda x:coefficients(basis,x.double()).float()
                residual=coord(issued-raw)
                if t:
                    h=coord(history)
                    b=coord(raw)
                    recent=h[:,-1]
                    past_slope=(recent-h[:,-1-LAG])/LAG
                    initial_delta=b[:,0]-recent
                    coarse=b[:,:4].mean(1)-recent
                    raw_slope=(b[:,LAG]-b[:,0])/LAG
                    current=residual[:,:GROUP].mean(1)
                    own_slope=(residual[:,LAG]-residual[:,0])/LAG
                    prev=previous[:,-GROUP:].mean(1)
                    prev_slope=(previous[:,-1]-previous[:,-1-LAG])/LAG
                    shared=(recent,past_slope,initial_delta,coarse,raw_slope,current)
                    options=(
                        (current,own_slope),
                        (prev,own_slope),
                        (current,prev_slope),
                        (prev.roll(5,dims=-1),own_slope),
                    )
                    for mode,alternative in zip(ARMS,options):
                        features[mode].append(torch.cat((*shared,*alternative),dim=1).cpu())
                    label=coord(actual-issued).unflatten(1,(5,GROUP)).mean(2)[:,:2].flatten(1,2)
                    targets.append(label.cpu())
                    samples.extend(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t) for row in rows)
                previous=residual
                history=issued
    assert trace.calls==len(cases)*40
    return pd.DataFrame(samples),{k:torch.cat(v) for k,v in features.items()},torch.cat(targets),trace.calls


def fit(x,y,schedule,seed):
    from torch import nn
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Conv2d(32,24,3,padding=1),nn.SiLU(),
                      nn.Conv2d(24,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,8,1)).cuda()
    mean=x.mean((0,2,3),keepdim=True).cuda()
    std=x.std((0,2,3),keepdim=True).cuda().clamp_min(1.e-6)
    unit=y.square().mean().sqrt().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(schedule),eta_min=.00005)
    for index in schedule:
        opt.zero_grad(set_to_none=True)
        inp=((x[index].cuda()-mean)/std).clamp(-12.,12.)
        (net(inp)-y[index].cuda()/unit).square().mean().backward()
        opt.step()
        rate.step()
    return net.eval(),dict(mean=mean,std=std,unit=unit,network=net.state_dict(),optimizer=opt.state_dict())


@torch.inference_mode()
def score(net,pack,x,y):
    entries=[]
    for offset in range(0,len(x),48):
        input=x[offset:offset+48].cuda()
        target=y[offset:offset+48].cuda()
        pred=net(((input-pack["mean"])/pack["std"]).clamp(-12.,12.))*pack["unit"]
        target=target.unflatten(1,(2,4))
        pred=pred.unflatten(1,(2,4))
        axes=(2,3,4)
        energy=target.square().mean(axes)
        benefit=(2*pred*target-pred.square()).mean(axes)
        entries.append(torch.cat((energy,benefit),dim=1).cpu())
    return pd.DataFrame(torch.cat(entries).numpy(),columns=("energy_early","energy_next","gain_early","gain_next"))


def paired(data):
    result=[]
    for (scope,time),rows in data.assign(boundary=np.where(data.t==20,"second","later")).groupby(["scope","boundary"]):
        for site in ("early","next"):
            grouped=rows.groupby(["condition","file","arm"])[["energy_"+site,"gain_"+site]].mean()
            gain=grouped["gain_"+site].unstack().assign(field_energy=grouped["energy_"+site].unstack().current,zero=0.)
            for candidate,ref in (("current","zero"),("level","current"),("level","misplaced"),("trend","current")):
                output=gain_difference(gain,candidate,ref)
                result.append(dict(scope=scope,boundary=time,site=site,arm=candidate,control=ref,**output))
    return pd.DataFrame(result)


def run(seed):
    native=Native()
    model,ledger=load("propagate",seed,MovingPatchState,paths)
    fit_ds,held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    scopes={"source_fit":fit_ds,"source_new_origins":fit_ds,"source_held_re":held,"development":dev}
    data={}
    for mode,dataset in scopes.items():
        data[mode]=collect(native,model,dataset,starts(dataset,mode,seed))
        print(seed,mode,len(data[mode][0]),flush=True)
    train,x,y,_=data["source_fit"]
    cutoff=data["source_new_origins"][0].groupby("file").origin.first()
    assert all(row.origin+220<=cutoff[row.file] for row in train.itertuples())
    masses=train.groupby(["condition","file"]).size()
    w=np.array([1/(len(masses.loc[r.condition])*masses[(r.condition,r.file)]) for r in train.itertuples()])
    rng=np.random.default_rng(seed+8801)
    schedule=rng.choice(len(train),size=(420,48),p=w/w.sum())
    rows,packs=[],{}
    for mode in ARMS:
        net,pack=fit(x[mode],y,schedule,seed)
        packs[mode]=pack
        for label,(cases,inputs,target,_) in data.items():
            measurements=score(net,pack,inputs[mode],target)
            rows.append(pd.concat((cases,measurements),axis=1).assign(scope=label,arm=mode,seed=seed))
    report=pd.concat(rows,ignore_index=True)
    master=dict(seed=seed,registered_model=ledger["weight"],native=sha(CHECKPOINT),code=sha(Path(__file__)),
                calls={name:x[3] for name,x in data.items()},steps=len(schedule),batch=48)
    atomic_save(dict(choices=schedule,weights=packs,config=master),ROOT/"weights"/f"{TAG}_{seed}.pt")
    report.to_csv(R/f"{TAG}_{seed}_windows.csv.gz",index=False)
    summary=paired(report)
    summary.to_csv(R/f"{TAG}_{seed}_paired.csv",index=False)
    (R/f"{TAG}_{seed}_audit.json").write_text(json.dumps(master,indent=2)+"\n")
    print(summary.query('scope!="source_fit"').round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
