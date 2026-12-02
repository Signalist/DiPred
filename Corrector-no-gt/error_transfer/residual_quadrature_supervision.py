"""Test whether explicit supervision of signed phase overcomes the dominance of the window mean."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from flow import sha
from .full_residual_train import atomic_save
from .residual_quadrature import build,measure,measure_main,write_results
from .residual_quadrature_data import R,TAG,carrier,data

ARMS=("phase_aux","amp_aux")
STEPS=320
WIDTH=12


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    root=R.parent/"weights"
    return root/(stem+".pt"),root/(stem+"_resume.pt"),R/(stem+"_curve.csv")


def phase_loss(pred,truth,axis):
    # Estimate the error in the signed coefficient averaged across each 4x4 patch.
    # The power denominator only depends on the observed waveform.
    covariance=F.avg_pool2d(((pred-truth)*axis).mean(2),4)
    power=F.avg_pool2d(axis.square().mean(2),4)
    return (covariance.square()/(power+.1)).mean()


def train(arm,seed,ds,dev,schedule):
    net=build(WIDTH,"phase",seed)
    selected,end,curvefile=paths(arm,seed)
    cfg=dict(arm=arm,seed=seed,steps=STEPS,width=WIDTH,source=sha(Path(__file__)),pool=ds["config"]["pool"],
             schedule=hashlib.sha256(json.dumps(schedule).encode()).hexdigest())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    first,best,clocked,curve=0,-np.inf,0.,[]
    if end.exists():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,clocked,curve=(ck[k] for k in ("step","best","seconds","curve"))
    clock=perf_counter();terms=[]
    for step in range(first+1,STEPS+1):
        ids,j=schedule[step-1]
        state=None
        if j:
            with torch.no_grad():
                _,state,_=net(ds["x"][ids,j-1].float(),ds["wave"][ids,j-1].float(),None)
        opt.zero_grad(set_to_none=True);loss=0.;extra=0.
        for t in range(j,j+3):
            x,w,y=(ds[k][ids,t].float() for k in ("x","wave","truth"))
            out,state,_=net(x,w,state)
            u,v=carrier(*w.unbind(1))
            more=phase_loss(out,y,v if arm=="phase_aux" else u)
            extra=extra+more/3
            loss=loss+((out-y).square().mean()+6*more)/3
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step();terms.append((float(loss.detach()),float(extra.detach())))
        if step%80==0:
            clocked+=perf_counter()-clock
            rows=measure(net,dev,"no_phase")
            # Select both arms by the actual added value of their emitted signed quadrature on dev.
            num=rows.query("t>=20").groupby(["condition","file"])[["gain","alternate","base"]].mean().groupby(level=0).mean().mean()
            phase=100*(num.gain-num.alternate)/num.base
            overall,wave=measure_main(rows);l,a=np.mean(terms,axis=0)
            curve.append(dict(step=step,seconds=clocked,mse_gain=overall,wave_gain=wave,phase_pp=phase,loss=l,projected_loss=a))
            if phase>best:
                best=phase;atomic_save(dict(config=cfg,step=step,best=best,model=net.state_dict()),selected)
            atomic_save(dict(config=cfg,model=net.state_dict(),step=step,best=best,seconds=clocked,curve=curve,
                optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,step,overall,phase,flush=True);terms.clear();clock=perf_counter()
    net.load_state_dict(torch.load(selected,map_location="cpu")["model"]);net.eval()
    for role,d in (("fit",ds),("dev",dev)):
        for action in ("no_phase","reverse"):
            write_results(measure(net,d,action),f"{TAG}_{arm}_{seed}_{role}_{action}")


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);a=p.parse_args()
    for seed in a.seeds:
        ds,dev=(data(r,seed) for r in ("fit","dev"))
        levels=np.array([r[2] for r in ds["config"]["cases"]])
        prob=np.array([1/(levels==v).sum() for v in levels]);prob/=prob.sum()
        rng=np.random.default_rng(seed+7708)
        program=[(rng.choice(len(levels),8,p=prob).tolist(),int(rng.integers(0,8))) for _ in range(STEPS)]
        for arm in ARMS:train(arm,seed,ds,dev,program)
