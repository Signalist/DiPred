"""Test whether the directly supervised tangent estimator can fit two particular source releases."""
import json
import numpy as np
import pandas as pd
import torch
from flow import fields,records,sha
from .data import ROOT
from .full_residual_learned_tangent import ErrorEstimate,response
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import wave
from .full_residual_train import atomic_save
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


@torch.no_grad()
def sample(model,draw,rows):
    seq=fields(rows,0,60)
    x=seq[:,:,:20].contiguous()
    predicted=[]
    def observe(t,h,p):
        predicted.append((draw.field,p))
    predict_without_source_donors(model,x,2,rows,observe)
    old_b,h=predicted[0]
    _,p=predicted[1]
    return (x,x,old_b,h,torch.ones(len(rows),device="cuda",dtype=torch.long)),seq[:,:,20:40]-h,seq[:,:,40:60]-p


@torch.no_grad()
def score(native,net,batch,rows,role,step):
    args,prev,e=batch
    result=[]
    for kind,q in (("estimate",net(*args)),("measured",wave(prev))):
        j=response(native,args[3],q,False)
        for r,m,g in zip(rows,e.square().mean((1,2,3,4)).tolist(),
                         (e.square()-(e-j).square()).mean((1,2,3,4)).tolist()):
            result.append(dict(role=role,step=step,arm=kind,file=r["file"],condition=r["re"],origin=r["start"],
                               mse=m,gain=g))
    return result


if __name__=="__main__":
    configure("cuda")
    torch.manual_seed(42)
    source=sorted(records("train"),key=lambda r:(r["re"],r["aoa"]))
    files=[source[0],source[-1]]
    train=[dict(r,start=0) for r in files]
    check=[dict(r,start=400) for r in files]
    model=Forecast()
    draw=IssuedDraw(model.gain.path.native.native)
    model.gain.path.native=draw
    native=draw.native
    a=sample(model,draw,train)
    b=sample(model,draw,check)
    net=ErrorEstimate().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.0012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,320,eta_min=.00008)
    out=[]
    args,_,e=a
    scale=wave(args[0]).square().mean((1,2,3,4)).clamp_min(.005**2)
    for step in range(321):
        if step%80==0:
            out.extend(score(native,net,a,train,"fit",step))
            out.extend(score(native,net,b,check,"different_origin",step))
        if step==320:
            break
        pred=response(native,args[3],net(*args),True)
        loss=((wave(e)-pred).square().mean((1,2,3,4))/scale).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.))
        assert np.isfinite(grad)
        optim.step()
        sched.step()
    d=pd.DataFrame(out)
    d.to_csv(ROOT/"results/full_residual_tangent_fitcheck.csv",index=False)
    ck=dict(model=net.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),step=320,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),source=train,
            optimizer_tangent_draws=640,code_sha256=sha(ROOT/"full_residual_tangent_fitcheck.py"))
    atomic_save(ck,ROOT/"weights/full_residual_tangent_fitcheck.pt")
    vals=d.groupby(["step","role","arm"])[["gain","mse"]].mean()
    print((100*vals.gain/vals.mse).unstack([1,2]).round(3).to_string())
