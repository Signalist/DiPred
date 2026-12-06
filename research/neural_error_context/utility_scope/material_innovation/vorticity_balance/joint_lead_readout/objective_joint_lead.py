"""Hold architecture and batches fixed while changing first-lead training credit."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_cylinder_state import schedule
from joint_lead_model import JointHead
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import read_json, write
from train_joint_lead import HERE, JointPanel, OUT as UNIFORM, STEPS
from train_lead_transition import Issued, PREVIOUS_STACK
from train_prefix import COMPRESS, configure

OUT=HERE/"objective_runs"
ARMS=("free","joint")
COEFFICIENT=1/20
PROBES=(1,4,60,240,480,600)


def source_first_scale(fit):
    error=(fit.base[:,:,0]-fit.truth[:,:,0]).square().mean((1,2,3)).cpu().numpy()
    return fit.idx.assign(scale=error).groupby(["file","rate"]).scale.mean().groupby("rate").mean()


def grad_geometry(base,boundary,network):
    pars=list(network.parameters())
    def flatten(loss):
        fields=torch.autograd.grad(loss,pars,retain_graph=True)
        return torch.cat([v.detach().reshape(-1) for v in fields])
    u,v=flatten(base),flatten(boundary)
    norm_u,norm_v=u.norm(),v.norm()
    return float(norm_v/norm_u.clamp_min(1e-15)), float((u@v)/(norm_u*norm_v).clamp_min(1e-15))


def fit_head(arm,seed,fit,held,order,scale,first_scale,root):
    out=root/arm
    out.mkdir(exist_ok=True)
    receipt=out/"receipt.json"
    if receipt.exists():
        proof=read_json(receipt)
        assert all(digest(out/k)==v for k,v in proof["products"].items())
        return
    torch.manual_seed(seed)
    model=JointHead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    train,probes,validation,products=[],[],[],{}
    start=perf_counter()
    for step,ids in enumerate(order,1):
        optimizer.zero_grad(set_to_none=True)
        point,latent,weight=fit.predict(model,arm,ids)
        base=fit.base[ids]
        if step==1:
            assert torch.equal(point,base) and torch.equal(weight,torch.ones_like(weight))
        per_lead=(point-fit.truth[ids]).square().mean((1,3,4))
        whole=(per_lead.mean(1)/scale[ids]).mean()
        extra=COEFFICIENT*(per_lead[:,0]/first_scale[ids]).mean()
        if step in PROBES:
            ratio,cosine=grad_geometry(whole,extra,model)
            probes.append(dict(update=step,gradient_ratio=ratio,gradient_cosine=cosine))
        total=whole+extra
        total.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        if step==4:
            assert min(model.query[0].weight.grad.norm(),model.log_weight.weight.grad.norm()).item()>0
        optimizer.step()
        with torch.no_grad():
            val=torch.stack((total,whole,extra,per_lead.mean(),per_lead[:,0].mean(),per_lead[:,-5:].mean(),
                             (point-base).square().mean(),latent.var(),weight.var(),g)).cpu().tolist()
        assert np.isfinite(val).all()
        train.append((step,*val))
        if step in STEPS:
            estimate=held.issue(model.eval(),arm)
            validation.extend(dict(r,checkpoint=step) for r in rows(held.meta,arm+"_boundary",estimate,held.truth,held.base))
            w=out/f"step{step}.pt"
            torch.save(model.state_dict(),w)
            products[w.name]=digest(w)
            model.train()
            print(seed,arm,step,round(val[3],9),"seconds",round(perf_counter()-start,2),flush=True)
    logs=dict(train=pd.DataFrame(train,columns=("update","loss","whole_normalized","boundary_weighted",
                                               "mse","first","late5","delta_energy","state_variance",
                                               "precision_variance","gradient")),
              gradients=pd.DataFrame(probes))
    for k,p in logs.items():
        p.to_csv(out/f"{k}.csv",index=False)
        products[f"{k}.csv"]=digest(out/f"{k}.csv")
    p=out/"physical_leads.csv.gz"
    pd.DataFrame(validation).to_csv(p,index=False,compression=COMPRESS)
    products[p.name]=digest(p)
    write(receipt,dict(seed=seed,arm=arm,updates=len(order),coefficient=COEFFICIENT,
                       parameters=sum(v.numel() for v in model.parameters()),products=products,
                       independent_confirmation_opened=0))


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    upstream=UNIFORM/str(seed)
    receipt=read_json(upstream/"freeze.json")
    assert digest(upstream/"lock.json")==receipt["lock"]
    f=Issued(seed)
    fit,held=[JointPanel(panel,seed) for panel in ("fit","source_held")]
    for p in (fit,held):
        p.prepare(f)
        p.target()
    scale=read_json(upstream/"lock.json")["scales"]
    normalizer=fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in scale.items()}).to_numpy())
    source_scale=source_first_scale(fit)
    first=fit.x.new_tensor(fit.idx.rate.map(source_scale).to_numpy())
    order=schedule(fit.idx,seed,STEPS[-1])
    draws=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert [j for b in order for j in b.tolist()]==pd.read_csv(draws).position.tolist()
    pin=dict(code=digest(Path(__file__)),protocol=digest(HERE/"BOUNDARY_OBJECTIVE.md"),
             uniform=digest(upstream/"freeze.json"),source_first={str(k):v for k,v in source_scale.items()},
             draws=digest(draws),coefficient=COEFFICIENT,new_native_denoises=0,independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        assert read_json(lock)==pin
    else:
        write(lock,pin)
    for arm in ARMS:
        fit_head(arm,seed,fit,held,order,normalizer,first,root)
    write(root/"freeze.json",dict(lock=digest(lock),seed=seed,selection=600,arms={
        k:digest(root/k/"receipt.json") for k in ARMS},independent_confirmation_opened=0,new_native_denoises=0))


def restore(seed,arms=ARMS):
    root=OUT/str(seed)
    f=read_json(root/"freeze.json")
    assert f["lock"]==digest(root/"lock.json")
    heads={}
    for arm in arms:
        folder=root/arm
        r=folder/"receipt.json"
        assert digest(r)==f["arms"][arm]
        w=folder/"step600.pt"
        assert digest(w)==read_json(r)["products"][w.name]
        m=JointHead().cuda().eval()
        m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        heads[arm]=m
    return heads


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    train(p.parse_args().seed)
