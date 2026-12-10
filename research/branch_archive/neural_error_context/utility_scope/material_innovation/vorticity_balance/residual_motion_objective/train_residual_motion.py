"""Train a matched readout with signed or magnitude-only lag supervision."""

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
from objective_joint_lead import COEFFICIENT, OUT as PRIOR, PROBES, grad_geometry
from physical_metrics import rows
from run_innovations import read_json, write
from train_joint_lead import JointPanel, STEPS
from train_lead_transition import Issued, PREVIOUS_STACK
from train_prefix import COMPRESS, configure

HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"
ARMS=("vector","magnitude")
LAGS=(1,4)
LAG_WEIGHT=1/40


def differences(pred,lag):
    return pred[:,:,lag:]-pred[:,:,:-lag]


def rate_scale(fit,lag):
    change=differences(fit.truth-fit.base,lag)
    err=change.square().mean((1,2,3,4)).cpu().numpy()
    return fit.idx.assign(var=err).groupby(["file","rate"])["var"].mean().groupby("rate").mean()


def loss_for(point,truth,base,arm):
    chosen=point-base
    target=truth-base
    values=[]
    for lag in LAGS:
        a,b=differences(chosen,lag),differences(target,lag)
        if arm=="vector":
            loss=(a-b).square().mean((1,2,3,4))
        else:
            loss=(a.norm(dim=1)-b.norm(dim=1)).square().mean((1,2,3))*.5
        values.append(loss)
    return torch.stack(values,dim=1)


def fit_arm(arm,seed,panels,draws,scale,first,lag_scales,root):
    fit,held=panels
    p=root/arm
    p.mkdir(exist_ok=True)
    receipt=p/"receipt.json"
    if receipt.exists():
        d=read_json(receipt)
        assert all(digest(p/k)==v for k,v in d["products"].items())
        return
    torch.manual_seed(seed)
    model=JointHead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    trace,geometry,evidence,products=[],[],[],{}
    start=perf_counter()
    for step,idx in enumerate(draws,1):
        optimizer.zero_grad(set_to_none=True)
        point,latent,weight=fit.predict(model,"free",idx)
        base,truth=fit.base[idx],fit.truth[idx]
        if step==1:
            assert torch.equal(point,base) and torch.equal(weight,torch.ones_like(weight))
        squared=(point-truth).square().mean((1,3,4))
        whole=(squared.mean(1)/scale[idx]).mean()
        boundary=COEFFICIENT*(squared[:,0]/first[idx]).mean()
        by_lag=loss_for(point,truth,base,arm)/lag_scales[idx]
        temporal=LAG_WEIGHT*by_lag.sum(1).mean()
        if step in PROBES:
            a,c=grad_geometry(whole+boundary,temporal,model)
            geometry.append(dict(update=step,gradient_ratio=a,gradient_cosine=c))
        total=whole+boundary+temporal
        total.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        q,m=(v.weight.grad.norm() for v in (model.query[0],model.log_weight))
        if step==4:
            assert min(q.item(),m.item())>0
        optimizer.step()
        with torch.no_grad():
            value=torch.stack((total,whole,boundary,temporal,by_lag[:,0].mean(),by_lag[:,1].mean(),
                               squared.mean(),squared[:,0].mean(),squared[:,-5:].mean(),
                               (point-base).square().mean(),latent.var(),weight.var(),g,q,m)).cpu().tolist()
        assert np.isfinite(value).all()
        trace.append((step,*value))
        if step in STEPS:
            output=held.issue(model.eval(),"free")
            evidence.extend(dict(v,checkpoint=step) for v in rows(held.meta,arm,output,held.truth,held.base))
            w=p/f"step{step}.pt"
            torch.save(model.state_dict(),w)
            products[w.name]=digest(w)
            model.train()
            print(seed,arm,step,"fit MSE",f"{value[6]:.8f}","seconds",round(perf_counter()-start,2),flush=True)
    cols=("update","loss","scaled_mse","first_weighted","lag_weighted","normalized_lag1","normalized_lag4",
          "mse","first","late5","delta_energy","latent_variance","weight_variance","grad","query_grad","weight_grad")
    pd.DataFrame(trace,columns=cols).to_csv(p/"train.csv",index=False)
    pd.DataFrame(geometry).to_csv(p/"gradients.csv",index=False)
    pd.DataFrame(evidence).to_csv(p/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    products.update({k:digest(p/k) for k in ("train.csv","gradients.csv","physical_leads.csv.gz")})
    write(receipt,dict(arm=arm,seed=seed,updates=len(draws),parameters=sum(v.numel() for v in model.parameters()),
                       products=products,zero_delta_at_initialization=True,independent_confirmation_opened=0))


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    previous=PRIOR/str(seed)
    from train_joint_lead import OUT as UNIFORM
    clock=read_json(UNIFORM/str(seed)/"lock.json")["scales"]
    old=read_json(previous/"lock.json")
    assert digest(previous/"lock.json")==read_json(previous/"freeze.json")["lock"]
    fit,held=[JointPanel(p,seed) for p in ("fit","source_held")]
    f=Issued(seed)
    for p in (fit,held):
        p.prepare(f)
        p.target()
    draw=schedule(fit.idx,seed,STEPS[-1])
    prior_draw=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert digest(prior_draw)==old["draws"] and [j for q in draw for j in q.tolist()]==pd.read_csv(prior_draw).position.tolist()
    def scale(source):
        return fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in source.items()}).to_numpy())
    motion=[rate_scale(fit,j) for j in LAGS]
    lags=torch.stack([scale(v) for v in motion],1)
    stamp=dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
               previous_objective=digest(previous/"freeze.json"),draws=digest(prior_draw),lag_weight=LAG_WEIGHT,
               lag_scales=[{str(k):float(w) for k,w in v.items()} for v in motion],
               new_native_denoises=0,independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        assert read_json(lock)==stamp
    else:
        write(lock,stamp)
    for arm in ARMS:
        fit_arm(arm,seed,(fit,held),draw,scale(clock),scale(old["source_first"]),lags,root)
    write(root/"freeze.json",dict(seed=seed,lock=digest(lock),checkpoint=600,
          arms={k:digest(root/k/"receipt.json") for k in ARMS},new_native_denoises=0,independent_confirmation_opened=0))


def restore(seed,arms=ARMS):
    root=OUT/str(seed)
    f=read_json(root/"freeze.json")
    assert f["lock"]==digest(root/"lock.json")
    out={}
    for name in arms:
        p=root/name
        r=p/"receipt.json"
        w=p/"step600.pt"
        assert digest(r)==f["arms"][name] and digest(w)==read_json(r)["products"][w.name]
        m=JointHead().cuda().eval()
        m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        out[name]=m
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    train(p.parse_args().seed)
