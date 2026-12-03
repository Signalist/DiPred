"""Learn source-only readouts of the same-time or measured child-loss phase directions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import BATCH
from .data import Episodes, ROOT, groups
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .phase_child_direction import coefficient_rms, masks, normalize
from .phase_residual_supervision import (FRAMES, MAX_COEFFICIENT, REGIONS, R,
                                        decomposition, expand, model_for, tile_average)
from .transport_split_score import PULSES

TAG = "phase_child_observer"
ARMS = ("child", "current")
AXES = (1, 2, 3, 4)
STEPS = 400
MINIBATCH = 12


class PhaseReadout(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv3d(10, 16, 3, stride=(1,2,2), padding=1), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool3d(REGIONS), nn.Conv3d(16, 1, 1), nn.Tanh(),
        )
        nn.init.zeros_(self[-2].weight)
        nn.init.zeros_(self[-2].bias)

    def forward(self,x):
        return MAX_COEFFICIENT*super().forward(x)


def keys(ds,role,seed):
    cases=ds.cases(200,role,seed)
    if role=="dev":
        return cases
    by_file={}
    for r in cases:
        by_file.setdefault(r["file"],[]).append(r)
    return [item for rows in by_file.values() for item in (rows[0],rows[-1])]


@torch.no_grad()
def collect(native, model, ds, role, seed):
    cases=keys(ds,role,seed)
    rows=[]
    data={k:[] for k in ("features","child","current","energy")}
    image={k:[] for k in ("base_raw","b","numeric","unit","basis","prefix","later")}
    with Trajectory(native) as trace:
        for batch in groups(cases,BATCH):
            seq=ds.load(batch,200)
            prefix=seq[:,:,:FRAMES].contiguous()
            h=prefix
            ctx=model.prepare(prefix)
            center,unit=ctx[0][:2]
            for t in range(0,200,FRAMES):
                if t not in PULSES:
                    h,_=trace.issue(model,ctx,h,t)
                    continue
                trace.stages.clear()
                raw,a,b=model.core.issue(native,ctx[0],h,t)
                assert trace.stages==[99,66,33,0]
                base,num,coef,basis=model.parts(ctx,h,raw,a,b)
                now=seq[:,:,t+FRAMES:t+2*FRAMES]
                later=seq[:,:,t+2*FRAMES:t+3*FRAMES]
                current,_,_=decomposition((now-center)/unit-base,basis)
                energy=tile_average(basis.square())
                fit,_=masks(later)
                with torch.enable_grad():
                    phase=torch.zeros_like(coef,requires_grad=True)
                    candidate=(raw+a+(b+(num+expand(phase)*basis)*unit)).contiguous()
                    child,_=trace.issue(model,ctx,candidate,t+FRAMES)
                    loss=((child[:,:,fit]-later[:,:,fit])/unit.flatten()[:,None,None]).square().sum()
                    grad,=torch.autograd.grad(loss,(phase,))
                direction=normalize(grad,energy,coefficient_rms(current,energy))
                z=torch.cat(((raw-center)/unit,base,(h-center)/unit,basis,ctx[1]),1)
                data["features"].append(F.avg_pool3d(z,(1,2,2)).cpu())
                for name,values in (("child",direction),("current",current),("energy",energy)):
                    data[name].append(values.cpu())
                if role=="dev":
                    p=dict(base_raw=raw+a,b=b,numeric=num,unit=unit,basis=basis,prefix=prefix,later=later)
                    for k,v in p.items():
                        image[k].append(v.cpu())
                rows.extend(dict(seed=seed,t=t,condition=c["re"],file=c["file"],origin=c["start"]) for c in batch)
                h=(raw+a+(b+(num+expand(coef)*basis)*unit)).contiguous()
        expected=len(cases)*4*(200//FRAMES+len(PULSES))
        assert trace.calls==expected
    return (pd.DataFrame(rows),{k:torch.cat(v) for k,v in data.items()},
            {k:torch.cat(v) for k,v in image.items()} if role=="dev" else {},expected)


def confidence(energy):
    return energy/(energy+energy.mean(AXES,keepdim=True).clamp_min(1.e-10))


def fit(data,rows,seed,arm,config):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+941)
    model=PhaseReadout().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=1.e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.00009)
    choices=np.asarray(rows.index[~rows.condition.isin(config["held_re"])])
    labels=data[arm]
    samples,history=[],[]
    for step in range(1,STEPS+1):
        batch=torch.tensor(rng.choice(choices,MINIBATCH,replace=False))
        p=model(data["features"][batch].cuda())
        target=labels[batch].cuda()
        weight=confidence(data["energy"][batch].cuda())
        loss=((p-target).square()*weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        lr.step()
        samples.append(loss.detach())
        if step%80==0:
            history.append(dict(arm=arm,step=step,loss=torch.stack(samples).mean().item()))
            samples.clear()
    file=ROOT/"weights"/f"{TAG}_{seed}_{arm}.pt"
    atomic_save(dict(config=dict(**config,arm=arm),model=model.state_dict(),optimizer=optimizer.state_dict(),
                     scheduler=lr.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                     numpy_rng=rng.bit_generator.state),file)
    pd.DataFrame(history).to_csv(R/f"{TAG}_{seed}_{arm}_curve.csv",index=False)
    return model.eval()


@torch.inference_mode()
def estimate(readers,data,keys,role):
    records=[]
    estimates={}
    energy=data["energy"]
    importance=confidence(energy)
    for arm,reader in readers.items():
        predicted=torch.cat([reader(x.cuda()).cpu() for x in data["features"].split(MINIBATCH)])
        estimates[arm]=predicted
        for label in ARMS:
            target=data[label]
            product=(predicted*target*energy).mean(AXES)
            norm=coefficient_rms(predicted,energy)*coefficient_rms(target,energy)
            cos=product/norm.clamp_min(1.e-18)
            metric=torch.stack((((predicted-target).square()*importance).mean(AXES),
                                (target.square()*importance).mean(AXES),cos),1)
            for key,v in zip(keys.to_dict("records"),metric.tolist()):
                records.append(dict(**key,role=role,arm=arm,label=label,mse=v[0],zero_mse=v[1],cosine=v[2]))
    return estimates,pd.DataFrame(records)


@torch.inference_mode()
def replay(native,model,images,estimates,keys):
    modes=("zero","child","current")
    records=[]
    with Trajectory(native) as trace:
        for ii in range(0,len(keys),BATCH):
            sl=slice(ii,ii+BATCH)
            p={k:v[sl].cuda() for k,v in images.items()}
            source=[torch.zeros_like(estimates["child"][sl]),estimates["child"][sl],estimates["current"][sl]]
            releases=[p["base_raw"]+(p["b"]+(p["numeric"]+expand(c.cuda())*p["basis"])*p["unit"]) for c in source]
            # All the model's physical lead-dependent context is evaluated at each episode's next release.
            for j,row in enumerate(keys.iloc[ii:ii+BATCH].itertuples(index=False)):
                # Match metadata when different pulses happen to share a batch.
                pre=p["prefix"][j:j+1].expand(len(modes),-1,-1,-1,-1).contiguous()
                context=model.prepare(pre)
                h=torch.stack([v[j] for v in releases])
                y,_=trace.issue(model,context,h,int(row.t)+FRAMES)
                actual=p["later"][j:j+1]
                _,held=masks(actual)
                metric=(y-actual).square()
                for arm,overall,hold in zip(modes,metric.mean(AXES).tolist(),metric[:,:,held].mean((1,2)).tolist()):
                    records.append(dict(**row._asdict(),arm=arm,mse=overall,held_mse=hold))
        assert trace.calls==len(keys)*len(modes)*4
    return pd.DataFrame(records),trace.calls


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    native=Native()
    model,meta=model_for(native,a.seed,"ordered",last=True)
    source,data,_,source_calls=collect(native,model,Episodes("dipred","fit"),"fit",a.seed)
    regimes=sorted(source.condition.unique())
    config=dict(seed=a.seed,checkpoint=meta["sha256"],steps=STEPS,batch=MINIBATCH,
                held_re=[float(regimes[i]) for i in (1,4,7)],native=sha(CHECKPOINT),code=sha(Path(__file__)))
    source["fit"]=~source.condition.isin(config["held_re"])
    readers={arm:fit(data,source,a.seed,arm,config) for arm in ARMS}
    _,training=estimate(readers,data,source,"source")
    dev,matrix,images,dev_calls=collect(native,model,Episodes("dipred","dev"),"dev",a.seed)
    estimates,testing=estimate(readers,matrix,dev,"dev")
    complete=pd.concat((training,testing),ignore_index=True)
    complete["split"]=np.where(complete.role.eq("dev"),"dev",np.where(complete.fit.fillna(False),"fit","held_re"))
    complete.to_csv(R/f"{TAG}_{a.seed}_skills.csv.gz",index=False)
    skill=complete.groupby(["split","arm","label","condition","file"])[["mse","zero_mse","cosine"]].mean().groupby(
        level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
    skill["gain_pct"]=100*(1-skill.mse/skill.zero_mse)
    skill.to_csv(R/f"{TAG}_{a.seed}_skills_summary.csv")
    print(skill.round(6).to_string(),flush=True)
    outcome,extra=replay(native,model,images,estimates,dev)
    outcome.to_csv(R/f"{TAG}_{a.seed}_replay.csv.gz",index=False)
    paired=[]
    for metric in ("mse","held_mse"):
        tab=outcome.groupby(["condition","file","arm"])[metric].mean().unstack("arm")
        for arm,control in (("child","zero"),("current","zero"),("child","current")):
            v=(-tab).assign(field_energy=tab[control])
            paired.append(dict(seed=a.seed,metric=metric,arm=arm,control=control,**gain_difference(v,arm,control)))
    report=pd.DataFrame(paired)
    report.to_csv(R/f"{TAG}_{a.seed}_paired.csv",index=False)
    (R/f"{TAG}_{a.seed}_budget.json").write_text(json.dumps(dict(**config,
        source_cases=len(source)//len(PULSES),dev_cases=len(dev)//len(PULSES),
        source_sample_calls=source_calls,dev_sample_calls=dev_calls,replay_sample_calls=extra),indent=2)+"\n")
    print(report.round(6).to_string(index=False),flush=True)
