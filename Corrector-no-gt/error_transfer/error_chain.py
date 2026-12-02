"""Fuse level and signed-change estimates with a learned conditional Gaussian chain on physical time."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import sha
from .data import ROOT
from .full_residual_train import atomic_save
from .residual_change import dataset

TAG="error_chain"
ARMS=("joint","local","constant")
CONTROL_ARMS=("constant_local","constant_direct")
TRAINING_CONTROL=("constant_repeat",)
STEPS=480


def paths(arm,seed,width):
    stem=f"{TAG}_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def differences(field,boundary):
    return field-torch.cat((boundary,field[:,:,:-1]),2)


def solve(level,change,node,edge,kind):
    """Return offset and response to the previous window's last residual for each of four segments."""
    d=list(level.unbind(2));b=list(change.unbind(2))
    a=list(node.unbind(2));w=list(edge.unbind(2))
    # Normal equations of sum a_i (r_i-d_i)^2 + w_i (r_i-r_(i-1)-b_i)^2.
    diag=[v+u for v,u in zip(a,w)]
    rhs=[v*x+u*y for v,x,u,y in zip(a,d,w,b)]
    for j in range(len(w)-1):
        diag[j]=diag[j]+w[j+1]
        rhs[j]=rhs[j]-w[j+1]*b[j+1]
    if kind=="local":
        # One conditional minimization per site, given the adjacent direct estimates.
        # Both edge directions, precisions and the actual incoming state remain available.
        for j in range(len(w)):
            if j:rhs[j]=rhs[j]+w[j]*d[j-1]
            if j+1<len(w):rhs[j]=rhs[j]+w[j+1]*d[j+1]
        bias=[v/s for v,s in zip(rhs,diag)]
        influence=[w[0]/diag[0]]+[torch.zeros_like(w[0]) for _ in w[1:]]
    else:
        source=[w[0]]+[torch.zeros_like(w[0]) for _ in w[1:]]
        for j in range(1,len(w)):
            ratio=w[j]/diag[j-1]
            diag[j]=diag[j]-ratio*w[j]
            rhs[j]=rhs[j]+ratio*rhs[j-1]
            source[j]=source[j]+ratio*source[j-1]
        bias=[u/v for u,v in zip(rhs,diag)]
        influence=[u/v for u,v in zip(source,diag)]
        for j in range(len(w)-2,-1,-1):
            coef=w[j+1]/diag[j]
            bias[j]=bias[j]+coef*bias[j+1]
            influence[j]=influence[j]+coef*influence[j+1]
    return torch.stack(bias,2),torch.stack(influence,2)


class ResidualChain(nn.Module):
    def __init__(self,width,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Conv3d(16,width,(3,3,3),padding=1),nn.SiLU(),
                               nn.Conv3d(width,width,3,padding=(1,2,2),dilation=(1,2,2)),nn.SiLU(),
                               nn.Conv3d(width,8,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.global_precision=nn.Parameter(torch.zeros(1,4,1,1,1))

    def potentials(self,x,last,action="normal"):
        v=self.net(torch.cat((x,differences(x,last)),1).contiguous(memory_format=torch.channels_last_3d))
        level,change,scale_level,scale_change=v.chunk(4,1)
        local=torch.cat((scale_level,scale_change),1)
        logits=self.global_precision+(local if self.arm not in ("constant",*CONTROL_ARMS,*TRAINING_CONTROL) else local*0)
        if action=="global":
            logits=self.global_precision.expand_as(logits)
        node,edge=torch.exp(3*torch.tanh(logits/3)).chunk(2,1)
        return level,change,node,edge

    def forward(self,x,last,parent,action="normal"):
        level,change,node,edge=self.potentials(x,last,action)
        if action=="reverse_change":change=-change
        if action=="clear":parent=torch.zeros_like(parent)
        if self.arm in ("constant_direct","constant_repeat") or action=="direct":
            return level,(level,change,node,edge)
        kind="local" if self.arm in ("local","constant_local") or action=="local" else "joint"
        bias,multiplier=solve(level,change,node,edge,kind)
        return bias+multiplier*parent, (level,change,node,edge)


def sequence(net,x,action="normal"):
    n,t=x.shape[:2]
    # Time _within_ each example is never folded into the group convolution's batch dependencies.
    last=torch.cat((x[:,:1,:,:1],x[:,:-1,:,-1:]),1)
    level,change,node,edge=net.potentials(x.flatten(0,1),last.flatten(0,1),action)
    if net.arm in ("constant_direct","constant_repeat") or action=="direct":
        values=tuple(v.unflatten(0,(n,t)) for v in (level,change,node,edge))
        return values[0],values
    kind="local" if net.arm in ("local","constant_local") or action=="local" else "joint"
    z=change if action!="reverse_change" else -change
    off,fac=solve(level,z,node,edge,kind)
    off=off.unflatten(0,(n,t));fac=fac.unflatten(0,(n,t))
    previous=torch.zeros_like(off[:,0,:,:1]);results=[]
    for j in range(t):
        out=off[:,j]+fac[:,j]*previous
        results.append(out)
        if action!="clear":previous=out[:,:,-1:]
    return torch.stack(results,1),tuple(v.unflatten(0,(n,t)) for v in (level,change,node,edge))


def actual_change(e):
    parent=torch.cat((torch.zeros_like(e[:,:1,:,:1]),e[:,:-1,:,-1:]),1)
    return e-torch.cat((parent,e[:,:,:,:-1]),3)


def stats(net,d,action="normal"):
    rows=[]
    for i in range(0,len(d["x"]),4):
        x,e,base=(d[k][i:i+4] for k in ("x","e","mse"))
        v,(direct,change,node,edge)=sequence(net,x,action)
        delta=actual_change(e)
        m=lambda z:z.mean((2,3,4,5))
        g=lambda u,y:m(2*u*y-u.square())
        wave=v-v.mean(3,keepdim=True)
        values=torch.stack((base,g(v,e),g(direct,e),g(wave,e),m(delta.square()),m((delta-change).square()),
                            m((delta-actual_change(v)).square()),m(1/node),m(1/edge),
                            m((direct-e).square()*node),m((change-delta).square()*edge)),2).tolist()
        for (file,origin,re),ws in zip(d["config"]["episodes"][i:i+4],values):
            for j,cell in enumerate(ws):
                rows.append(dict(file=file,origin=origin,condition=re,t=20*j,**dict(zip(("base","gain","direct_gain",
                    "wave_gain","change_energy","edge_error","fused_change_error","pred_level_var","pred_change_var",
                    "level_standardized_mse","change_standardized_mse"),cell))))
    return pd.DataFrame(rows)


def summarize(frame):
    rows=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        f=frame[(frame.t>=lo-1)&(frame.t<hi)].groupby(["condition","file"]).mean(numeric_only=True)
        by=f.groupby(level=0).mean()
        for cond,m in [("equal_Re",by.mean()),*by.iterrows()]:
            rows.append(dict(condition=cond,lo=lo,hi=hi,gain_pct=100*m.gain/m.base,wave_pp=100*m.wave_gain/m.base,
                    fusion_over_direct_pp=100*(m.gain-m.direct_gain)/m.base,change_r2=100*(1-m.edge_error/m.change_energy),
                    fused_change_r2=100*(1-m.fused_change_error/m.change_energy),level_std_mse=m.level_standardized_mse,
                    change_std_mse=m.change_standardized_mse))
    return pd.DataFrame(rows)


def build(arm,seed,width):
    torch.manual_seed(seed)
    return ResidualChain(width,arm).to(device="cuda",memory_format=torch.channels_last_3d)


def fit(arm,seed,width,d,dev,plan):
    net=build(arm,seed,width)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    bestfile,last,curvefile=paths(arm,seed,width)
    cfg=dict(arm=arm,seed=seed,width=width,code=sha(Path(__file__)),pool=d["config"]["pool"],
             schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),steps=STEPS,windows=10,
             params=sum(p.numel() for p in net.parameters()))
    first,best,curve,sec=0,-np.inf,[],0.
    if last.exists():
        ck=torch.load(last,map_location="cpu")
        previous="b66b20a3ba882dc59ccbde7d25b57d3897739a4582b5507d6957c8917231767d"
        if arm in ARMS and ck["config"]["code"]==previous:
            cfg["code"]=previous  # Original three arms use identical equations and training.
        if arm in ARMS+CONTROL_ARMS and ck["config"]["code"]=="ddd782ea78080380e4ee25ceecf4c5a1598d1d8d45d05b3207e7d58e282697b1":
            cfg["code"]=ck["config"]["code"]
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,curve,sec=(ck[k] for k in ("step","best","curve","seconds"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    clock=perf_counter();losses=[]
    for step in range(first+1,STEPS+1):
        idx=plan[step-1];x,y=d["x"][idx],d["e"][idx]
        v,(u,b,node,edge)=sequence(net,x)
        delta=y if arm=="constant_repeat" else actual_change(y)
        nll=(node*(u-y).square()-node.log()+edge*(b-delta).square()-edge.log()).mean()
        loss=(v-y).square().mean()+.25*nll
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            sec+=perf_counter()-clock
            with torch.inference_mode():
                s=summarize(stats(net,dev)).query('condition=="equal_Re" and lo==21 and hi==200').iloc[0]
            curve.append(dict(step=step,seconds=sec,loss=np.mean(losses),gain=s.gain_pct,fusion_pp=s.fusion_over_direct_pp))
            if s.gain_pct>best:
                best=s.gain_pct;atomic_save(dict(config=cfg,model=net.state_dict(),best=best,step=step),bestfile)
            atomic_save(dict(config=cfg,step=step,best=best,curve=curve,seconds=sec,model=net.state_dict(),
                             optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),last)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("chain",seed,arm,step,round(s.gain_pct,3),round(s.fusion_over_direct_pp,3),flush=True)
            losses.clear();clock=perf_counter()
    net.load_state_dict(torch.load(bestfile,map_location="cpu")["model"])
    with torch.inference_mode():
        for role,ds in (("fit",d),("dev",dev)):
            modes=("normal","local","global","reverse_change","clear") if arm=="joint" and role=="dev" else ("normal",)
            for mode in modes:
                df=stats(net,ds,mode)
                stem=ROOT/"results"/f"{TAG}_{arm}_w{width}_{seed}_{role}_{mode}"
                df.to_csv(str(stem)+".csv.gz",index=False);summarize(df).to_csv(str(stem)+"_summary.csv",index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--arms",nargs="+",choices=ARMS+CONTROL_ARMS+TRAINING_CONTROL,default=list(ARMS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--width",type=int,default=12)
    a=p.parse_args()
    for seed in a.seeds:
        d,dev=(dataset(seed,role) for role in ("fit","dev"))
        re=np.array([r[2] for r in d["config"]["episodes"]]);prob=np.array([1/(re==v).sum() for v in re]);prob/=prob.sum()
        rng=np.random.default_rng(seed+3017)
        plan=[rng.choice(len(re),4,p=prob).tolist() for _ in range(STEPS)]
        for arm in a.arms:fit(arm,seed,a.width,d,dev,plan)
