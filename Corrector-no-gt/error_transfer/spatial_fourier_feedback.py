"""Compare space-phase-aware residual propagation at the original Simple parameter budget."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT,Native,sha
from .contrast_evolution import schedule_digest
from .contrast_evolution_score import components
from .data import ROOT,Episodes,groups
from .full_residual import draw
from .full_residual_train import atomic_save
from .metrics import record
from .residual_change_data import segments,expand
from .simple_res_correspondence import Correspondence
from .simple_res_dynamics import SCALE,STEPS,batch_plan
from .simple_res_dynamics_score import PERIODS
from .simple_res_pool_long import extension_plan,paths as original_paths
from .spatial_fourier_residual import PATCH,analyze,band_masks,synthesize

TAG="spatial_fourier_feedback"
R=ROOT/"results"
ARMS=("phase","amplitude","current_only")
ACTIONS=("normal","reverse","no_phase","reset")
BUDGET=2*STEPS


def carrier(delta):
    # The long-wavelength band had the clearest phase alignment in the source-only screen.
    z=analyze(segments(delta))
    low=z*band_masks(z)[0]
    # Spatial quadrature along x, preserving the real-valued DC/Nyquist convention.
    h=low.new_full((PATCH//2+1,),-1j)
    h[0]=h[-1]=0
    return expand(synthesize(low)),expand(synthesize(low*h))


def release(n,net,history,state,arm,action="normal"):
    raw=draw(n,history)
    gates=[]
    def collect(i,d,g,m):gates.append((d,g))
    net.observe=collect
    try:
        base=SCALE*net((history-n.mean)/n.std,(raw-n.mean)/n.std)
    finally:net.observe=None
    if state is None:
        return (raw+base).contiguous(),base,(base,base,raw)
    amp,phase=carrier(raw-history)
    a,b=(v[1] for v in gates)
    radius=(a.square()+b.square()+1.e-12).sqrt().clamp_min(1.)
    a,b=a/radius,b/radius
    if arm=="amplitude":
        delta=((a+b)/2**.5)*amp
    elif action=="no_phase":
        delta=a*amp
    elif action=="reverse":
        delta=a*amp-b*phase
    else:
        delta=a*amp+b*phase
    past=base if arm=="current_only" or action=="reset" else state
    gate=gates[0][0]/16
    estimate=base+gate*(past+delta-base)
    return (raw+estimate).contiguous(),estimate,(base,past+delta,raw)


def paths(arm,seed):
    name=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(name+".pt"),ROOT/"weights"/(name+"_resume.pt"),R/(name+"_curve.csv")


@torch.inference_mode()
def evaluate(n,net,ds,arm,seed,H=200,extra=False,action="normal",detail=False):
    cases=[dict(r,start=s) for r in ds.rows for s in (100,300,500)] if extra else ds.cases(H,"dev")
    trace=[];rows=[];blocks=[];changes=[]
    def call(_,args):
        if not trace:assert not args[0].count_nonzero()
        trace.append(int(args[1][0]))
    hook=n.net.net.register_forward_pre_hook(call)
    try:
        for batch in groups(cases,1 if detail else 4):
            seq=ds.load(batch,H);h=seq[:,:,:20].contiguous();state=None;errors=[];old=None
            for t in range(0,H,20):
                trace.clear()
                h,state,(base,prop,raw)=release(n,net,h,state,arm,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if detail:
                    record(rows,"dipred",seed,"dev",arm,batch,t,h,y);errors.append(h-y)
                    c=batch[0];target=(y-raw).mean(2);estimate=state.mean(2);direct=base.mean(2)
                    if old is not None:
                        d=target-old[0];p=estimate-old[1];b=direct-old[2]
                        avg=lambda z:float(z.square().mean())
                        changes.append(dict(t=t,file=c["file"],condition=c["re"],origin=c["start"],
                            change_mse=avg(d-p),change_direct=avg(d-b),change_target=avg(d),
                            same_history_direct=avg(raw+base-y),same_history_prop=avg(raw+prop-y),same_history_actual=avg(h-y)))
                    old=target,estimate,direct
                else:
                    values=(h-y).square().mean((1,2,3,4)).tolist()
                    rows.extend(dict(t=t,file=r["file"],condition=r["re"],mse=v) for r,v in zip(batch,values))
            if detail:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=H:
                        blocks.append(dict(file=c["file"],origin=c["start"],condition=c["re"],lo=lo,hi=hi,
                                           **components(errors[(lo-1)//20:hi//20])))
    finally:hook.remove()
    return tuple(pd.DataFrame(x) for x in (rows,blocks,changes))


def train(n,ds,dev,arm,seed,plans):
    net=Correspondence(seed,"pool_fixed",n.std).cuda()
    reference=torch.load(original_paths("pool_fixed",seed)[1],map_location="cpu")["config"]
    signature=[schedule_digest(p) for p in plans]
    assert signature==[reference["first_schedule"],reference["extra_schedule"]]
    bestfile,last,curvefile=paths(arm,seed)
    cfg=dict(seed=seed,arm=arm,source=sha(Path(__file__)),transform=sha(ROOT/"spatial_fourier_residual.py"),
             steps=BUDGET,params=sum(p.numel() for p in net.parameters()),schedule=signature,backbone=sha(CHECKPOINT))
    assert cfg["params"]==3042
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,calls,seconds,curve=0,np.inf,0,0.,[]
    if last.exists():
        ck=torch.load(last,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,calls,seconds,curve=(ck[k] for k in ("step","best","calls","seconds","curve"))
    start=perf_counter();log=[]
    for i in range(first+1,BUDGET+1):
        if i==STEPS+1:
            for group in opt.param_groups:group["lr"]=group["initial_lr"]=.0005
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
        batch,burn,length=plans[(i-1)//STEPS][(i-1)%STEPS]
        seq=ds.load(batch,20*(burn+length));history=seq[:,:,:20].contiguous();state=None
        with torch.no_grad():
            for _ in range(burn):history,state,_=release(n,net,history,state,arm)
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+length):
            history,state,_=release(n,net,history,state,arm)
            y=seq[:,:,20+20*j:40+20*j]
            loss=loss+((history-y)/SCALE).square().mean()/length
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        calls+=len(batch)*4*(burn+length);log.append((float(loss.detach()),float(grad)))
        if i%160==0:
            seconds+=perf_counter()-start
            tab,*_=evaluate(n,net,dev,arm,seed)
            mse=tab.query('t>=20').groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
            l,g=np.mean(log,axis=0)
            curve.append(dict(step=i,mse=mse,calls=calls,seconds=seconds,loss=l,grad=g))
            if mse<best:
                best=mse;atomic_save(dict(config=cfg,model=net.state_dict(),step=i,mse=mse),bestfile)
            atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best,curve=curve,calls=calls,seconds=seconds,
                optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print(seed,arm,i,mse,flush=True);log.clear();start=perf_counter()


def load(n,arm,seed):
    saved,last,_=paths(arm,seed)
    assert torch.load(last,map_location="cpu")["step"]==BUDGET
    net=Correspondence(seed,"pool_fixed",n.std).cuda()
    net.load_state_dict(torch.load(saved,map_location="cpu")["model"])
    return net.eval(),sha(saved)


def stem(arm,seed,extra,action):
    return f"{TAG}_{arm}_{seed}_{'extra' if extra else 'dev'}_{action}"


def score(n,ds,arm,seed,extra,action):
    net,digest=load(n,arm,seed)
    rows=evaluate(n,net,ds,arm,seed,200 if extra else 400,extra,action,True)
    prefix=stem(arm,seed,extra,action)
    for z,key in zip(rows,("windows","parts","changes")):
        z.assign(weight_sha256=digest).to_csv(R/f"{prefix}_{key}.csv.gz",index=False)
    print(prefix,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("train","score"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--actions",nargs="+",choices=ACTIONS,default=["normal"])
    p.add_argument("--extra",action="store_true");a=p.parse_args()
    n=Native();dev=Episodes("dipred","dev")
    if a.task=="train":ds=Episodes("dipred","fit")
    for seed in a.seeds:
        if a.task=="train":plans=[batch_plan(ds,seed),extension_plan(ds,seed)]
        for arm in a.arms:
            if a.task=="train":train(n,ds,dev,arm,seed,plans)
            else:
                for action in a.actions:score(n,dev,arm,seed,a.extra,action)
