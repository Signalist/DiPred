"""Learn signed two-component residual projections on a common single-draw history."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, sha
from .data import ROOT
from .full_residual_train import atomic_save
from .parent_error_state import BATCH, SEEDS, STEPS, Trajectories, mean_sq, oscillation, schedule
from .vector_contrast_probe import quarter_turn

TAG = "vector_direction_estimator"
R = ROOT/"results"
SIDE=4
LEADS=5


def compress(value):
    return F.avg_pool3d(value,(LEADS,SIDE,SIDE))


def expand(value):
    return value.repeat_interleave(LEADS,2).repeat_interleave(SIDE,3).repeat_interleave(SIDE,4)


def features(data, ids, j):
    x,_,_,_,applied,error=data.batch(ids,j)
    u=compress(torch.cat((x,applied),dim=1))
    power=compress(applied.square().mean(1,keepdim=True))
    parallel=compress((error*applied).mean(1,keepdim=True))
    perpendicular=compress((error*quarter_turn(applied)).mean(1,keepdim=True))
    y=torch.cat((parallel,perpendicular),dim=1)
    return u,power,y,applied,error


def build(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    width=12
    m=nn.Sequential(nn.Conv3d(10,width,3,padding=1),nn.SiLU(),
                    nn.Conv3d(width,width,3,padding=1),nn.SiLU(),nn.Conv3d(width,2,1)).cuda()
    nn.init.zeros_(m[-1].weight)
    nn.init.zeros_(m[-1].bias)
    return m


def support(prediction):
    parallel,perpendicular=prediction.chunk(2,dim=1)
    amplitude=(1+parallel).clamp(.5,1.5)
    angle=torch.atan2(perpendicular,1+parallel).clamp(-math.pi/2,math.pi/2)
    return expand(amplitude),expand(angle)


@torch.inference_mode()
def evaluate(model,data):
    rows=[]
    for j in range(1,10):
        for ids in torch.arange(len(data.cases),device="cuda").split(8):
            x,p,m,original,error=features(data,ids,j)
            output=model(x)
            strength,angle=support(output)
            direct=strength*original
            turn=strength*(angle.cos()*original+angle.sin()*quarter_turn(original))
            opposite=strength*(angle.cos()*original-angle.sin()*quarter_turn(original))
            truth=m[:,1]
            prediction=output[:,1]
            orient=(truth*prediction>0)*truth.abs()
            values=[mean_sq(error),mean_sq(oscillation(error))]
            for value in (direct,turn,opposite):
                left=error-(value-original)
                values.extend((mean_sq(left),mean_sq(oscillation(left))))
            values.extend((orient.mean((1,2,3)),truth.abs().mean((1,2,3)),angle.square().mean((1,2,3,4))))
            for i,v in zip(ids.tolist(),torch.stack(values,dim=1).tolist()):
                file,origin,re=data.cases[i]
                names=("base","base_wave","amplitude","amplitude_wave","rotation","rotation_wave","reverse","reverse_wave",
                       "correct_weight","sign_weight","angle_energy")
                rows.append(dict(file=file,origin=origin,condition=re,t=20*j,**dict(zip(names,v))))
    return pd.DataFrame(rows)


def metrics(rows):
    x=rows.groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean().mean()
    return dict(rotation_gain=100*(1-x.rotation/x.base),amplitude_gain=100*(1-x.amplitude/x.base),
                rotation_extra=100*(1-x.rotation/x.amplitude),
                phase_wave_pp=100*(x.amplitude_wave-x.rotation_wave)/x.base,
                reverse_difference=100*(1-x.rotation/x.reverse),
                sign_accuracy=100*x.correct_weight/x.sign_weight,angle_rms_deg=180/math.pi*x.angle_energy**.5)


def run(seed, std):
    fit,dev=[Trajectories(seed,role,std) for role in ("fit","dev")]
    plan=schedule(fit,seed)
    model=build(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    config=dict(seed=seed,fit=fit.digest,dev=dev.digest,steps=STEPS,code=sha(Path(__file__)),
                params=sum(v.numel() for v in model.parameters()),tile=SIDE,pieces=LEADS)
    chosen=ROOT/"weights"/f"{TAG}_{seed}.pt"
    last=ROOT/"weights"/f"{TAG}_{seed}_resume.pt"
    curve,best,offset=[],float("inf"),0
    if last.exists():
        state=torch.load(last,map_location="cpu")
        assert state["config"]==config
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        lr.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        curve,best,offset=[state[k] for k in ("curve","best","step")]
    loss_values=[]
    for step,(ids,j) in enumerate(plan[offset:],offset+1):
        x,p,target,*_=features(fit,torch.as_tensor(ids,device="cuda"),torch.as_tensor(j,device="cuda"))
        w=p+.0025
        loss=((model(x)*w-target).square()/w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        loss_values.append(float(loss.detach()))
        if step%80==0:
            frame=evaluate(model,dev)
            result=metrics(frame)
            curve.append(dict(step=step,loss=np.mean(loss_values),**result))
            selection=frame.groupby(["condition","file"]).rotation.mean().groupby(level=0).mean().mean()
            if selection<best:
                best=selection
                atomic_save(dict(config=config,step=step,model=model.state_dict(),dev=result),chosen)
            atomic_save(dict(config=config,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                        scheduler=lr.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                        curve=curve,best=best),last)
            pd.DataFrame(curve).to_csv(R/f"{TAG}_{seed}_curve.csv",index=False)
            print(seed,step,result,flush=True)
            loss_values.clear()
    model.load_state_dict(torch.load(chosen,map_location="cpu")["model"])
    tables=[]
    for role,data in (("fit",fit),("dev",dev)):
        table=evaluate(model,data).assign(seed=seed,role=role,weight_sha256=sha(chosen))
        table.to_csv(R/f"{TAG}_{seed}_{role}.csv.gz",index=False)
        for lo,hi in ((21,40),(21,200),(161,200)):
            part=table[(table.t>=lo-1)&(table.t<hi)]
            tables.append(dict(seed=seed,role=role,lo=lo,hi=hi,condition="equal_Re",**metrics(part)))
            tables.extend(dict(seed=seed,role=role,lo=lo,hi=hi,condition=re,**metrics(g))
                          for re,g in part.groupby("condition"))
    return pd.DataFrame(tables)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=parser.parse_args()
    std=torch.load(CHECKPOINT,map_location="cpu")["normalization"]["std"].cuda()
    table=pd.concat([run(seed,std) for seed in args.seeds])
    table.to_csv(R/f"{TAG}_summary.csv",index=False)
    print(table.query('condition=="equal_Re" and lo==21 and hi==200').round(4).to_string(index=False),flush=True)
