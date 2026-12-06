"""Fit a normalized grouped-risk objective with fixed physical directions and controls."""
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch

from fit_proposal import CENTER,SCOPES,SEEDS
from fit_probe import relative_energy,retained
from fit_readout import LocalReadout,combine,outputs,rows
from kinematics_data import device,digest
from readout_data import FIT,VALID,load_data
from support_data import HERE

ARMS=("risk_mean","risk_robust","risk_energy")


def bins(frame,ids):
    assigned=pd.Series(index=frame.index,dtype="object")
    for domain, block in frame.iloc[ids].groupby("domain",sort=True):
        numeric=pd.to_numeric(block.group,errors="raise")
        splits=np.array_split(np.unique(numeric),4 if domain=="numerical_cylinder" else 2)
        for label,states in enumerate(splits):
            assigned.loc[block.index[numeric.isin(states)]]=f"{domain}:{label}"
    assert assigned.iloc[ids].notna().all()
    return assigned


class BinaryBatches:
    def __init__(self,metadata,condition,train,seed):
        self.rng=np.random.default_rng(seed)
        source=metadata.iloc[train].assign(condition=condition.iloc[train])
        self.sets=[]
        self.weights=[]
        for _,first in source.groupby("domain",sort=True):
            groups=list(first.groupby("condition",sort=True))
            for _,same in groups:
                files=[r.index.to_numpy() for _,r in same.groupby("file")]
                self.sets.append(files)
                self.weights.append(1./len(groups))
        self.weights=np.array(self.weights)/sum(self.weights)

    def draw(self):
        out=[]
        for name in self.rng.choice(len(self.sets),6,p=self.weights,replace=False):
            a=self.sets[name]
            out += [self.rng.choice(a[k]) for k in self.rng.choice(len(a),4,replace=len(a)<4)]
        return np.asarray(out)


def physical_norm(metadata,condition,train):
    grouped=metadata.iloc[train].assign(condition=condition.iloc[train])
    scales=grouped.groupby(["condition","rate","file"]).prior.mean().groupby(level=[0,1]).mean().to_dict()
    w=[max(scales.get((c,r),1.),1e-10) for c,r in zip(condition,metadata.rate)]
    return torch.tensor(w,device="cuda",dtype=torch.float32)


def risk_loss(x,energy,arm):
    grouped=x.reshape(6,4).mean(-1)
    mean=grouped.mean()
    if arm=="risk_robust":
        tau=.025
        worst=tau*(torch.logsumexp(grouped/tau,0)-math.log(len(grouped)))
        return .35*mean+.65*worst
    if arm=="risk_energy":
        return mean+.35*energy.mean()
    return mean


@torch.no_grad()
def validate(net,va,vm,ii):
    net.eval()
    values=[]
    for k in range(0,len(ii),28):
        ids=ii[k:k+28]
        d,_=outputs(net,va,ids,1)
        values.extend((va["risk"][ids]+d).cpu().tolist())
    return relative_energy(values,vm.iloc[ii])


def register(scope,seed,tr,va,tm,vm,identities,steps,arms):
    idx,vidx=(retained(m,scope) for m in (tm,vm))
    cond=bins(tm,idx)
    normal=physical_norm(tm,cond,idx)
    path=HERE/f"robust_{scope}_{seed}"
    path.mkdir(exist_ok=True)
    keys=["role","domain","file","group","rate","member","origin"]
    tm[keys].assign(train_condition=cond,retained=cond.notna()).to_csv(path/"scope.csv.gz",index=False)
    for arm in arms:
        torch.manual_seed(seed)
        net=LocalReadout(tr["feat"].shape[-1]).cuda()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
        batch=BinaryBatches(tm,cond,idx,seed)
        best=float("inf")
        list_of=[]
        sequence=hashlib.sha256()
        file=path/f"{arm}.pt"
        for step in range(steps+1):
            record=dict(step=step)
            if step%150==0:
                v=validate(net,va,vm,vidx)
                record["selection"]=v
                if v<best:
                    selected,best=step,v
                    torch.save(dict(width=tr["feat"].shape[-1],weights=net.state_dict()),file)
            if step<steps:
                net.train()
                ii=batch.draw()
                sequence.update(ii.tobytes())
                excess,coeff=outputs(net,tr,ii,1)
                energy=(coeff.square()*tr["norm"][ii][...,:2]).sum(-1).mean((1,2))
                loss=risk_loss(excess/normal[ii],energy/normal[ii],arm)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                assert torch.isfinite(grad)
                optimizer.step()
                record.update(train=float((tr["risk"][ii]+excess).mean()),
                    loss=float(loss.detach()),energy=float(energy.mean()),grad=float(grad),
                    state_grad=float(net[0].weight.grad.norm()))
            list_of.append(record)
        assert list_of[0]["energy"]==0 and max(a["state_grad"] for a in list_of[1:6])>0
        pd.DataFrame(list_of).to_csv(path/f"{arm}_training.csv",index=False)
        file.with_suffix(".json").write_text(json.dumps(dict(scope=scope,seed=seed,arm=arm,weight=digest(file),
            code=digest(HERE/"fit_robust.py"),data=identities,fit=len(idx),validation=len(vidx),steps=steps,
            selected=selected,score=best,sampler=sequence.hexdigest()),indent=2)+"\n")
        print(scope,seed,arm,selected,round(best,7),flush=True)


def fit(scopes,seeds,steps,arms):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    data={r:load_data(r,None) for r in FIT+VALID}
    ids={r:data[r]["identity"] for r in FIT+VALID}
    tr,va=(combine(CENTER,r,data) for r in (FIT,VALID))
    tm,vm=(rows(r,data).assign(prior=x["risk"].cpu().numpy()) for x,r in ((tr,FIT),(va,VALID)))
    for scope in scopes:
        for seed in seeds:
            register(scope,seed,tr,va,tm,vm,ids,steps,arms)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=(42,))
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    fit(a.scopes,a.seeds,a.steps,a.arms)
