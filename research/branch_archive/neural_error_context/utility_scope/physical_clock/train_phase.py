"""Fit matched temporal and spatial phase readouts."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from fit_calibrator import coverage_weights
from fit_probe import SampleWindows,relative_energy,retained
from kinematics_data import device,digest
from phase_data import ARMS,arm_spec,load_phase
from phase_inputs import CONTEXT_CONTROLS,readout_input
from readout_data import FIT,VALID,frozen_state
from shared_directions import HERE,SCOPES
from train_clock import KnotReadout


def combine(series,roles):
    keys=("full","history","risk","scale")+tuple(f"{b}_{k}" for b in
           ("center","temporal","displaced") for k in ("target","gram"))
    d={k:torch.cat([series[r][k] for r in roles]).cuda() for k in keys}
    d["phase"]=series[roles[0]]["phase"].cuda()
    return d,pd.DataFrame([m for r in roles for m in series[r]["meta"]]).assign(prior=d["risk"].cpu().numpy())


def output(net,p,i,arm):
    basis,variables=arm_spec("center_full" if arm in CONTEXT_CONTROLS else arm)
    t=p[basis+"_target"][i]
    b=p[basis+"_gram"][i]
    z=net(readout_input(p[variables][i],arm),p["scale"][i],p["phase"][None].expand(len(i),-1,-1,-1,-1))
    z1,z2=z.unbind(-1)
    b0,b1,b2=b.unbind(-1)
    energy=(b0*z1.square()+2*b1*z1*z2+b2*z2.square()).mean((1,2,3))
    return energy-2*(t*z).sum(-1).mean((1,2,3)),z


@torch.no_grad()
def validate(net,val,metadata,i,arm):
    net.eval()
    score=[]
    for q in range(0,len(i),36):
        j=i[q:q+36]
        v,_=output(net,val,j,arm)
        score.extend((val["risk"][j]+v).cpu().tolist())
    return relative_energy(score,metadata.iloc[i])


def fit(scope,seed,steps,train,val,tm,vm,arms,provenance):
    idx,vidx=(retained(p,scope) for p in (tm,vm))
    w=coverage_weights(tm,idx)
    folder=HERE/f"phase_{scope}_{seed}"
    folder.mkdir(exist_ok=True)
    for arm in arms:
        torch.manual_seed(seed)
        width=train["full"].shape[-1]
        net=KnotReadout(width).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
        batch=SampleWindows(tm,idx,seed)
        stream=hashlib.sha256()
        log=[]
        best=float("inf")
        path=folder/f"{arm}.pt"
        for step in range(steps+1):
            row=dict(step=step)
            if step%150==0:
                v=validate(net,val,vm,vidx,arm)
                row["selection"]=v
                if v<best:
                    chosen,best=step,v
                    torch.save(dict(arm=arm,width=width,state=net.state_dict(),
                                    params=sum(x.numel() for x in net.parameters())),path)
            if step<steps:
                net.train()
                i=batch.draw()
                stream.update(i.tobytes())
                excess,a=output(net,train,i,arm)
                loss=(excess/w[i]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
                row.update(risk=float((train["risk"][i]+excess).mean()),loss=float(loss.detach()),
                           gradient=float(g),body_grad=float(net.body[0].weight.grad.norm()),
                           amplitude=float(a.square().mean().sqrt()))
            log.append(row)
        assert log[0]["amplitude"]==0. and max(x["body_grad"] for x in log[1:6])>0 and np.isfinite(best)
        pd.DataFrame(log).to_csv(folder/f"{arm}_training.csv",index=False)
        path.with_suffix(".json").write_text(json.dumps(dict(arm=arm,scope=scope,seed=seed,
            steps=steps,selected=chosen,validation_value=best,weights=digest(path),
            train=len(idx),validation=len(vidx),data=provenance,fitter=digest(HERE/"train_phase.py"),
            architecture=digest(HERE/"train_clock.py"),sampler=stream.hexdigest()),indent=2)+"\n")
        print(scope,seed,arm,chosen,round(best,7),flush=True)


def run(scopes,seeds,steps,arms):
    device()
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    model=frozen_state()
    data={r:load_phase(r,model) for r in FIT+VALID}
    (tra,tm),(va,vm)=(combine(data,r) for r in (FIT,VALID))
    manifest={r:data[r]["identity"] for r in FIT+VALID}
    for scope in scopes:
        for seed in seeds:
            fit(scope,seed,steps,tra,va,tm,vm,arms,manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=(42,))
    p.add_argument("--arms",nargs="+",choices=ARMS+CONTEXT_CONTROLS,default=ARMS)
    p.add_argument("--steps",type=int,default=1200)
    a=p.parse_args()
    run(a.scopes,a.seeds,a.steps,a.arms)
