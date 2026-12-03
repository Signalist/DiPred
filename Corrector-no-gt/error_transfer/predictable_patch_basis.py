"""Choose patch shapes by predictable signed change energy under legal observations."""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .patch_signed_change import starts
from .score_patch_coefficients import as_matrix
from .source_patch_chart import SOURCE_ASSET
from .train_signed_field import R, partitions
from .train_source_patch_chart import load

TAG = "predictable_patch_basis"
LAG = 4
SLOTS = ("native_input","ordered_history","misaligned_history")
TOLERANCE = .01


def lag(x):
    return x[:,:,LAG:]-x[:,:,:-LAG]


def statistics(inputs,target):
    # All covariances are in the same physical units and spatial patch layout.
    features=torch.cat([as_matrix(x) for x in inputs],dim=2).transpose(2,3).flatten(1,2)
    y=as_matrix(target).transpose(2,3).flatten(1,2)
    return (features.transpose(-2,-1)@features/features.size(1),
            features.transpose(-2,-1)@y/features.size(1),
            y.transpose(-2,-1)@y/features.size(1))


@torch.inference_mode()
def scan(native,model,dataset,cases):
    cumulants={arm:[[],[],[]] for arm in SLOTS}
    records=[]
    with Trajectory(native) as trace:
        for batch in groups(cases,4):
            truth=dataset.load(batch,200)
            history=truth[:,:,:20].contiguous()
            for t in range(0,200,20):
                release,raw=trace.issue(model,None,history,t)
                if t:
                    target=lag(truth[:,:,t+20:t+40]-release).double()
                    native_change,correction=lag(raw).double(),lag(release-raw).double()
                    before=lag(history).double()
                    base=(native_change,correction)
                    messages={
                        "native_input":(*base,native_change.roll(7,2)),
                        "ordered_history":(*base,before),
                        "misaligned_history":(*base,before.roll(7,2)),
                    }
                    for arm,values in messages.items():
                        for stored,v in zip(cumulants[arm],statistics(values,target)):
                            stored.append(v.cpu())
                    records.extend(dict(file=row["file"],condition=row["re"],origin=row["start"],t=t) for row in batch)
                history=release
    assert trace.calls==len(cases)*40
    return pd.DataFrame(records),{arm:tuple(torch.cat(v) for v in cumulants[arm]) for arm in SLOTS},trace.calls


def top(cov,rank=4):
    return torch.linalg.eigh(cov).eigenvectors[:,-rank:]


def weighted(rows,stats):
    result=[]
    for covariance in stats:
        re=[]
        for _,group in rows.groupby("condition"):
            files=[covariance[trajectory.index.to_list()].mean(0) for _,trajectory in group.groupby("file")]
            re.append(torch.stack(files).mean(0))
        result.append(torch.stack(re).mean(0))
    return result


def estimators(moment,bases):
    xx,xy,yy=moment
    eye=torch.eye(len(xx),dtype=xx.dtype)
    regularized=xx+TOLERANCE*xx.diagonal().mean()*eye
    coeff=torch.linalg.solve(regularized,xy)
    predicted_energy=xy.T@coeff
    sets={**bases,"fit_change":top(yy),"predictable":top(predicted_energy)}
    return coeff,sets


def assess(role,arm,rows,moments,coeff,bases):
    xx,xy,yy=moments
    total=yy.diagonal(dim1=-2,dim2=-1).sum(-1)
    predicted_error=yy-(coeff.T@xy + xy.transpose(-2,-1)@coeff)+coeff.T@xx@coeff
    frames=[]
    for name,q in bases.items():
        covariance=q.T@yy@q
        mse=(q.T@predicted_error@q).diagonal(dim1=-2,dim2=-1).sum(-1)
        energy=covariance.diagonal(dim1=-2,dim2=-1).sum(-1)
        frames.append(rows.assign(role=role,arm=arm,basis=name,energy=total.numpy(),
                                  covered=energy.numpy(),gain=(energy-mse).numpy()))
    return pd.concat(frames,ignore_index=True)


def run(seed):
    tick=time.perf_counter()
    torch.set_num_threads(4)
    native=Native()
    parent,ledger=load("energy_instant",seed)
    reference=json.loads(SOURCE_ASSET.read_text())["source_bases"]
    bases={key:torch.tensor(value,dtype=torch.float64) for key,value in reference.items()}
    fit,held=partitions(Episodes("dipred","fit"))
    dev=Episodes("dipred","dev")
    train={}
    out=[]
    budget={}
    for role,ds in (("source_fit",fit),("source_new_origins",fit),("source_held_re",held),("development",dev)):
        cases=starts(ds,role,seed)
        rows,covs,budget[role]=scan(native,parent,ds,cases)
        for arm in SLOTS:
            if role=="source_fit":
                train[arm]=estimators(weighted(rows,covs[arm]),bases)
            coeff,charts=train[arm]
            out.append(assess(role,arm,rows,covs[arm],coeff,charts))
        print(seed,role,len(rows),budget[role],flush=True)
    data=pd.concat(out,ignore_index=True)
    keys=["role","arm","basis"]
    stats=data.groupby([*keys,"condition","file"])[["energy","covered","gain"]].mean()
    summary=stats.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
    summary["capture_pct"]=100*summary.covered/summary.energy
    summary["explained_pct"]=100*summary.gain/summary.energy
    stem=f"{TAG}_{seed}"
    summary.to_csv(R/(stem+"_summary.csv"))
    data.to_csv(R/(stem+"_windows.csv.gz"),index=False)
    metadata=dict(seed=seed,backbone=sha(CHECKPOINT),reference=ledger["weight"],asset=sha(SOURCE_ASSET),
                  code=sha(Path(__file__)),calls=budget,lag=LAG,ridge=TOLERANCE,seconds=time.perf_counter()-tick,
                  shapes={arm:{k:q.tolist() for k,q in charts.items()} for arm,(_,charts) in train.items()},
                  prediction_matrices={arm:v.tolist() for arm,(v,_) in train.items()})
    (R/(stem+"_audit.json")).write_text(json.dumps(metadata,indent=2)+"\n")
    print(summary[["capture_pct","explained_pct"]].round(4).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
