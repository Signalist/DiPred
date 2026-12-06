"""Matched complete-window training of the learned precision."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from fit_cylinder_state import schedule
from joint_lead_model import ARMS, JointHead
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import read_json, write
from train_lead_transition import OUT as PARENT, PREVIOUS_STACK, Issued, LeadPanel
from train_prefix import COMPRESS, configure

HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"
STEPS=(240,480,600)


class JointPanel(LeadPanel):
    def predict(self,model,arm,idx):
        return model(self.proxy[idx],self.tokens[idx],self.base[idx],self.history[idx],arm)


def fit_one(arm,seed,fit,held,draws,scale,root):
    path=root/arm
    path.mkdir(exist_ok=True)
    receipt=path/"receipt.json"
    if receipt.exists():
        record=read_json(receipt)
        assert all(digest(path/k)==v for k,v in record["products"].items())
        return record
    torch.manual_seed(seed)
    model=JointHead().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0005)
    start=perf_counter()
    log,evidence,weights=[],[],{}
    for k,ids in enumerate(draws,1):
        optimizer.zero_grad(set_to_none=True)
        estimate,latent,weight=fit.predict(model,arm,ids)
        base=fit.base[ids]
        if k==1:
            assert torch.equal(estimate,base) and torch.equal(weight,torch.ones_like(weight))
        errs=(estimate-fit.truth[ids]).square().mean((1,3,4))
        loss=(errs.mean(1)/scale[ids]).mean()
        loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        grads=[layer.weight.grad.norm() for layer in (model.query[0],model.encoder[0],model.log_weight)]
        if k==4:
            assert all(float(v)>0 for v in grads)
        optimizer.step()
        with torch.no_grad():
            summary=torch.stack((loss,errs.mean(),errs[:,0].mean(),errs[:,:5].mean(),errs[:,-5:].mean(),
                                 (estimate-base).square().mean(),latent.var(),weight.mean(),weight.var(),
                                 weight[:,:,0].mean(),weight[:,:,-5:].mean(),gradient,*grads)).cpu().tolist()
        assert np.isfinite(summary).all()
        log.append((k,*summary))
        if k in STEPS:
            p=held.issue(model.eval(),arm)
            evidence.extend(dict(r,checkpoint=k) for r in rows(held.meta,arm,p,held.truth,held.base))
            w=path/f"step{k}.pt"
            torch.save(model.state_dict(),w)
            weights[w.name]=digest(w)
            model.train()
            print(seed,arm,k,"MSE",f"{summary[1]:.8f}","seconds",round(perf_counter()-start,2),flush=True)
    labels=("update","loss","mse","first","early5","late5","energy","latent_variance","weight_mean","weight_variance",
            "weight_first","weight_last5","gradient","query_gradient","support_gradient","weight_gradient")
    pd.DataFrame(log,columns=labels).to_csv(path/"train.csv",index=False)
    pd.DataFrame(evidence).to_csv(path/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    weights.update({k:digest(path/k) for k in ("train.csv","physical_leads.csv.gz")})
    record=dict(arm=arm,seed=seed,updates=len(draws),parameters=sum(v.numel() for v in model.parameters()),
                zero_delta_and_unit_weight_initialization=True,step4_gradient=dict(zip(labels[-3:],log[3][-3:])),
                products=weights)
    write(receipt,record)
    return record


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    source=PARENT/str(seed)
    previous=read_json(source/"lock.json")
    freeze=read_json(source/"freeze.json")
    assert digest(source/"lock.json")==freeze["lock"]
    f=Issued(seed)
    fit,held=[JointPanel(k,seed) for k in ("fit","source_held")]
    for p in (fit,held):
        p.prepare(f)
        p.target()
    draws=schedule(fit.idx,seed,STEPS[-1])
    order=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert digest(order)==previous["draws"]
    assert [j for d in draws for j in d.tolist()]==pd.read_csv(order).position.tolist()
    scale=fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in previous["scales"].items()}).to_numpy())
    lock=root/"lock.json"
    proof=dict(code=digest(Path(__file__)),model=digest(HERE/"joint_lead_model.py"),protocol=digest(HERE/"PROTOCOL.md"),
               frozen_reference=digest(source/"freeze.json"),draws=digest(order),scales=previous["scales"],
               new_native_denoises=0,independent_confirmation_opened=0)
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    runs={arm:fit_one(arm,seed,fit,held,draws,scale,root) for arm in ARMS}
    assert len({v["parameters"] for v in runs.values()})==1
    write(root/"freeze.json",dict(lock=digest(lock),seed=seed,checkpoint=600,new_native_denoises=0,
          independent_confirmation_opened=0,arms={k:digest(root/k/"receipt.json") for k in ARMS}))


def restore(seed,arms=ARMS):
    root=OUT/str(seed)
    proof=read_json(root/"freeze.json")
    assert proof["lock"]==digest(root/"lock.json")
    result={}
    for arm in arms:
        p=root/arm
        assert digest(p/"receipt.json")==proof["arms"][arm]
        w=p/"step600.pt"
        assert digest(w)==read_json(p/"receipt.json")["products"][w.name]
        m=JointHead().cuda().eval()
        m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        result[arm]=m
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    train(p.parse_args().seed)
