"""Fit and test conditional temporal precision on current autonomous histories."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import Native,sha
from .contrast_evolution_score import components
from .data import ROOT,Episodes,groups
from .error_chain import ARMS,CONTROL_ARMS,TRAINING_CONTROL,TAG,build,differences,paths as common_paths
from .full_residual_train import atomic_save
from .metrics import record
from .prefix_state_closed import paired_plan
from .residual_change_data import observe,expand,segments
from .simple_res_correspondence_score import load
from .simple_res_dynamics import SCALE
from .simple_res_dynamics_score import PERIODS

STEPS=160


def paths(arm,seed,width):
    stem=f"{TAG}_closed_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def trained(arm,seed,width,stage):
    select,last,_=(common_paths if stage=="common" else paths)(arm,seed,width)
    assert torch.load(last,map_location="cpu")["step"]==(480 if stage=="common" else STEPS)
    net=build(arm,seed,width)
    ck=torch.load(select,map_location="cpu");net.load_state_dict(ck["model"])
    return net.eval(),sha(select)


def release(pool,native,net,h,state,action="normal"):
    q,x=observe(pool,native,h)
    if state is None:
        prev=x[:,:,:1];parent=torch.zeros_like(q[:,:,:1])
    else:
        prev,parent=state
    v,raw=net(x,prev,parent,action)
    return (q+SCALE*expand(v)).contiguous(),(x[:,:,-1:],v[:,:,-1:]),(q,v,*raw)


@torch.inference_mode()
def assess(native,pool,net,ds,seed,horizon=200,action="normal",extra=False,full=False):
    cases=([dict(r,start=o) for r in ds.rows for o in (100,300,500)] if extra else ds.cases(horizon,"dev"))
    rows=[];parts=[];insights=[];trace=[]
    def count(_,args):
        if not trace:assert args[0].count_nonzero()==0
        trace.append(int(args[1][0]))
    hook=native.net.net.register_forward_pre_hook(count)
    try:
        for batch in groups(cases,1 if full else 4):
            seq=ds.load(batch,horizon);h=seq[:,:,:20].contiguous();state=past=None;errors=[]
            for t in range(0,horizon,20):
                trace.clear()
                h,state,(q,v,d,b,node,edge)=release(pool,native,net,h,state,action)
                assert trace==[99,66,33,0] and h.isfinite().all()
                y=seq[:,:,20+t:40+t]
                if full:
                    record(rows,"dipred",seed,"dev",net.arm,batch,t,h,y);errors.append(h-y)
                    e=segments((y-q)/SCALE)
                    delta=differences(e,torch.zeros_like(e[:,:,:1]) if past is None else past)
                    past=e[:,:,-1:]
                    insights.append(dict(file=batch[0]["file"],condition=batch[0]["re"],origin=batch[0]["start"],t=t,
                        mse=float((h-y).square().mean()),direct_mse=float((q+SCALE*expand(d)-y).square().mean()),
                        delta_energy=float(delta.square().mean()),delta_mse=float((b-delta).square().mean()),
                        precision_ratio=float((edge/node).mean())))
                else:
                    for c,m in zip(batch,(h-y).square().mean((1,2,3,4)).tolist()):
                        rows.append(dict(file=c["file"],condition=c["re"],t=t,mse=m))
            if full:
                c=batch[0]
                for lo,hi in PERIODS:
                    if hi<=horizon:
                        parts.append(dict(file=c["file"],origin=c["start"],condition=c["re"],lo=lo,hi=hi,
                            **components(errors[(lo-1)//20:hi//20])))
    finally:hook.remove()
    return pd.DataFrame(rows),pd.DataFrame(parts),pd.DataFrame(insights)


def fit(native,pool,ps,x,y,arm,seed,width,plan):
    head,source=trained(arm,seed,width,"common")
    bestfile,end,curvefile=paths(arm,seed,width)
    cfg=dict(source=sha(Path(__file__)),head=source,pool=ps,steps=STEPS,arm=arm,width=width,seed=seed,
             schedule=hashlib.sha256(json.dumps([([(r["file"],r["start"]) for r in batch],burn) for batch,burn in plan]).encode()).hexdigest())
    if arm in CONTROL_ARMS+TRAINING_CONTROL:cfg["model_source"]=sha(ROOT/"error_chain.py")
    opt=torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    first,best,sec,calls,curve=0,np.inf,0.,0,[]
    if end.exists():
        ck=torch.load(end,map_location="cpu")
        previous="c2d07a6368f7f412eabd47b70ca396c084b96d60c08a4b07e3fbf07a90eb298f"
        if arm in ARMS and ck["config"]["source"]==previous:
            cfg["source"]=previous  # The added training arms leave the three parent releases unchanged.
        if arm in ARMS+CONTROL_ARMS and ck["config"]["source"]=="ff6bd88143a4c45b8cc52b74f346d1e4fe8858f36a1de47d82085f4a508463e0":
            cfg["source"]=ck["config"]["source"]
            if arm in CONTROL_ARMS and ck["config"].get("model_source")=="ddd782ea78080380e4ee25ceecf4c5a1598d1d8d45d05b3207e7d58e282697b1":
                cfg["model_source"]=ck["config"]["model_source"]
        assert ck["config"]==cfg
        head.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,sec,calls,curve=(ck[k] for k in ("step","best","seconds","calls","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    def check(step):
        nonlocal best
        rows,_,_=assess(native,pool,head,y,seed)
        score=rows.query("t>=20").groupby(["condition","file"]).mse.mean().groupby(level=0).mean().mean()
        if score<best:
            best=score;atomic_save(dict(config=cfg,model=head.state_dict(),step=step,mse=score),bestfile)
        return score
    if first==0:curve.append(dict(step=0,mse=check(0),calls=0,seconds=0.))
    clock=perf_counter();losses=[]
    for step in range(first+1,STEPS+1):
        batch,burn=plan[step-1];seq=x.load(batch,20*(burn+3));history=seq[:,:,:20].contiguous()
        state=None;past=torch.zeros_like(history[:,:,:1])
        with torch.no_grad():
            for j in range(burn):
                history,state,(q,*_)=release(pool,native,head,history,state)
                past=segments((seq[:,:,20+20*j:40+20*j]-q)/SCALE)[:,:,-1:]
        opt.zero_grad(set_to_none=True);loss=0.
        for j in range(burn,burn+3):
            history,state,(q,v,d,b,node,edge)=release(pool,native,head,history,state)
            truth=seq[:,:,20+20*j:40+20*j]
            # Privileged residuals supervise the two potentials; online state contains only predicted quantities.
            e=segments((truth-q.detach())/SCALE)
            delta=e if arm=="constant_repeat" else differences(e,past)
            past=e[:,:,-1:]
            nll=(node*(d-e).square()-node.log()+edge*(b-delta).square()-edge.log()).mean()
            loss=loss+(((history-truth)/SCALE).square().mean()+.25*nll)/3
        loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()));calls+=4*len(batch)*(burn+3)
        if step%80==0:
            sec+=perf_counter()-clock
            result=check(step)
            curve.append(dict(step=step,seconds=sec,calls=calls,mse=result,loss=np.mean(losses)))
            atomic_save(dict(config=cfg,model=head.state_dict(),step=step,best=best,curve=curve,calls=calls,seconds=sec,
                             optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False);print("chain closed",seed,arm,step,result,flush=True)
            losses.clear();clock=perf_counter()


def scored_name(stage,arm,width,seed,action,extra):
    return f"{TAG}_{stage}_{arm}_w{width}_{seed}_{action}_{'extra' if extra else 'dev'}"


def score(native,pool,ps,ds,stage,arm,seed,width,action,extra):
    head,hs=trained(arm,seed,width,stage)
    dfs=assess(native,pool,head,ds,seed,200 if extra else 400,action,extra,True)
    stem=scored_name(stage,arm,width,seed,action,extra)
    for d,k in zip(dfs,("windows","parts","readouts")):
        d.assign(head_sha256=hs,pool_sha256=ps).to_csv(ROOT/"results"/(stem+"_"+k+".csv.gz"),index=False)
    print(stem,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["train","score"]);p.add_argument("--stage",choices=["common","closed"],default="closed")
    p.add_argument("--arms",nargs="+",choices=ARMS+CONTROL_ARMS+TRAINING_CONTROL,default=list(ARMS));p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--width",type=int,default=12);p.add_argument("--extra",action="store_true")
    p.add_argument("--actions",nargs="+",choices=["normal","reverse_change","global","local","clear","direct"],default=["normal"])
    a=p.parse_args()
    native=Native();dev=Episodes("dipred","dev")
    if a.task=="train":tr=Episodes("dipred","fit")
    for seed in a.seeds:
        pool,ps=load("long_pool_fixed",seed,native);pool.requires_grad_(False)
        if a.task=="train":plan=paired_plan(tr,seed)[:STEPS]
        for arm in a.arms:
            if a.task=="train":fit(native,pool,ps,tr,dev,arm,seed,a.width,plan)
            else:
                for act in a.actions:score(native,pool,ps,dev,a.stage,arm,seed,a.width,act,a.extra)
