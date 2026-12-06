"""Matched decoder fits with either nominal or motion-clock axes and coefficients."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from clock_data import ARMS,load
from fit_calibrator import coverage_weights
from fit_probe import SampleWindows,relative_energy,retained
from kinematics_data import device,digest
from readout_data import FIT,VALID,frozen_state
from shared_directions import HERE,SCOPES


class KnotReadout(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(width,32,1),nn.SiLU(),
                                nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.out=nn.Conv2d(32,6,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,features,scale,phase):
        v=self.out(self.body(features.movedim(-1,1).contiguous()))
        knots=v.movedim(1,-1).unflatten(-1,(2,3)).tanh()*scale[...,None,None]
        return torch.einsum("btxyk,bxyak->btxya",phase,knots)


def use_motion_axis(arm):
    return arm in ("motion_axis","motion_both")


def use_motion_coeff(arm):
    return arm in ("motion_coeff","motion_both")


def join(packs,roles):
    all_x=[p for r in roles for p in packs[r]["meta"]]
    ts=("x","clock","scale","risk","frame_target","frame_gram","motion_target","motion_gram")
    d={k:torch.cat([packs[r][k] for r in roles]).cuda() for k in ts}
    d["frame"]=packs[roles[0]]["frame"].cuda()
    assert all(torch.equal(packs[roles[0]]["frame"],packs[r]["frame"]) for r in roles[1:])
    return d,pd.DataFrame(all_x).assign(prior=d["risk"].cpu().numpy())


def predict(net,data,i,arm):
    key="motion" if use_motion_axis(arm) else "frame"
    a=data[key+"_target"][i]
    b=data[key+"_gram"][i]
    phase=data["clock"][i] if use_motion_coeff(arm) else data["frame"][None].expand(len(i),-1,-1,-1,-1)
    predicted=net(data["x"][i],data["scale"][i],phase)
    c0,c1=predicted.unbind(-1)
    g0,g1,g2=b.unbind(-1)
    energy=(c0.square()*g0+2*c0*c1*g1+c1.square()*g2).mean((1,2,3))
    return energy-2*(a*predicted).sum(-1).mean((1,2,3)),energy,predicted


@torch.no_grad()
def evaluate(net,data,rows,i,arm):
    net.eval()
    scores=[]
    for lo in range(0,len(i),36):
        j=i[lo:lo+36]
        h,_,_=predict(net,data,j,arm)
        scores.extend((data["risk"][j]+h).cpu().tolist())
    return relative_energy(scores,rows.iloc[i])


def fit(scope,seed,train,val,tm,vm,steps,arms,provenance):
    out=HERE/f"fit_{scope}_{seed}"
    out.mkdir(exist_ok=True)
    good,selected=(retained(t,scope) for t in (tm,vm))
    scales=coverage_weights(tm,good)
    for arm in arms:
        torch.manual_seed(seed)
        w=train["x"].shape[-1]
        net=KnotReadout(w).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
        sample=SampleWindows(tm,good,seed)
        path=out/f"{arm}.pt"
        trace=[]
        best=float("inf")
        batches=hashlib.sha256()
        for step in range(steps+1):
            row=dict(step=step)
            if step%150==0:
                score=evaluate(net,val,vm,selected,arm)
                row["validation"]=score
                if score<best:
                    best,chosen=score,step
                    torch.save(dict(arm=arm,width=w,params=sum(p.numel() for p in net.parameters()),
                                    weights=net.state_dict()),path)
            if step<steps:
                net.train()
                i=sample.draw()
                batches.update(i.tobytes())
                risk,energy,coef=predict(net,train,i,arm)
                cost=(risk/scales[i]).mean()
                opt.zero_grad(set_to_none=True)
                cost.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
                row.update(physical_risk=float((train["risk"][i]+risk).mean()),loss=float(cost.detach()),
                       energy=float(energy.mean()),grad=float(g),body_grad=float(net.body[0].weight.grad.norm()),
                       coef_rms=float(coef.square().mean().sqrt()))
            trace.append(row)
        assert trace[0]["coef_rms"]==0. and max(x["body_grad"] for x in trace[1:6])>0 and np.isfinite(best)
        pd.DataFrame(trace).to_csv(out/f"{arm}_training.csv",index=False)
        path.with_suffix(".json").write_text(json.dumps(dict(arm=arm,scope=scope,seed=seed,
            sha=digest(path),train=len(good),validation=len(selected),steps=steps,
            chosen=chosen,score=best,sampler=batches.hexdigest(),prefrozen=provenance,
            fitter=digest(HERE/"train_clock.py"),arrays=digest(HERE/"clock_data.py")),indent=2)+"\n")
        print(scope,seed,arm,chosen,round(best,7),flush=True)


def run(scopes,seeds,steps,arms):
    device()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    state=frozen_state()
    data={r:load(r,state) for r in FIT+VALID}
    (tra,tm),(val,vm)=(join(data,r) for r in (FIT,VALID))
    provenance={r:data[r]["identity"] for r in FIT+VALID}
    for scope in scopes:
        for seed in seeds:
            fit(scope,seed,tra,val,tm,vm,steps,arms,provenance)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",choices=(42,7,109),type=int,default=(42,))
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    run(a.scopes,a.seeds,a.steps,a.arms)
