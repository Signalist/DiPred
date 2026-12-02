"""Learn the strength and temporal shape of a precision-fused residual from inference-time fields."""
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
from .error_chain import build as chain_model, paths as chain_paths, sequence, solve
from .full_residual_train import atomic_save
from .residual_change import dataset

TAG="error_chain_shape"
ARMS=("shape","amplitude","strength_only")
STEPS=480


def paths(arm,seed):
    stem=f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


class Waveform(nn.Module):
    def __init__(self,arm,width=16):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Conv2d(66,width,3,padding=1),nn.SiLU(),
                               nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(width,4,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,u,b,node,edge,parent,action="normal"):
        inputs=torch.cat([v.flatten(1,2) for v in (x,u,b,node.log(),edge.log(),parent)],1)
        a,s=self.net(inputs.contiguous(memory_format=torch.channels_last)).unsqueeze(2).chunk(2,1)
        strength=(s.tanh()*np.log(16.)).exp()
        if self.arm=="amplitude" or action=="fixed":strength=torch.ones_like(strength)
        bias,mult=solve(u,b,node,edge*strength,"joint")
        direction=(bias+mult*parent)-u
        norm=(direction.square().mean(2,keepdim=True)+1.e-4).sqrt()
        # Add an estimated residual amplitude in physical RMS units (normalized by training SCALE).
        # Matching both raw outputs in the amplitude branch keeps all decoder coefficients active.
        amplitude=a+s if self.arm!="strength_only" and action!="no_amplitude" else torch.zeros_like(a)
        out=u+direction+(amplitude/norm)*direction
        return out, strength, amplitude


def frozen(seed):
    path,last,_=chain_paths("joint",seed,12)
    assert torch.load(last,map_location="cpu")["step"]==480
    net=chain_model("joint",seed,12)
    net.load_state_dict(torch.load(path,map_location="cpu")["model"])
    return net.eval().requires_grad_(False),sha(path)


@torch.no_grad()
def prepare(seed,role,chain):
    data=dataset(seed,role)
    pots=[[] for _ in range(5)]
    for x in data["x"].split(4):
        v,parts=sequence(chain,x)
        parent=torch.cat((torch.zeros_like(v[:,:1,:,:1]),v[:,:-1,:,-1:]),1)
        for target,item in zip(pots,(*parts,parent)):
            target.append(item.flatten(0,1))
    return dict(x=data["x"].flatten(0,1),e=data["e"].flatten(0,1),base=data["mse"].flatten(0,1),
                potentials=[torch.cat(values) for values in pots],cases=data["config"]["episodes"],pool=data["config"]["pool"])


@torch.no_grad()
def assess(net,data,action="normal"):
    rows=[]
    for ids in torch.arange(len(data["x"]),device="cuda").split(16):
        p=[v[ids] for v in data["potentials"]]
        v,strength,amplitude=net(data["x"][ids],*p,action=action)
        u,b,node,edge,parent=p
        off,fac=solve(u,b,node,edge,"joint")
        nominal=off+fac*parent
        e=data["e"][ids]
        m=lambda z:z.mean((1,2,3,4))
        # Compare with the best collinear correction with the same dot-product amplitude.
        d=(nominal-u).double();update=(v-u).double()
        projected=d*(update*d).sum(2,keepdim=True)/d.square().sum(2,keepdim=True).clamp_min(1.e-20)
        aligned=u.double()+projected
        g=lambda w:m(2*w*e-w.square())
        values=torch.stack((data["base"][ids],g(v),g(nominal),g(u),g(aligned),g(v-v.mean(2,keepdim=True)),
                            m(strength.log().abs()),m(amplitude.abs())),1).tolist()
        for idx,vals in zip(ids.tolist(),values):
            file,origin,cond=data["cases"][idx//10]
            rows.append(dict(file=file,condition=cond,origin=origin,t=20*(idx%10),**dict(zip(("base","gain","nominal",
                "direct","aligned","wave","log_strength","amplitude"),vals))))
    return pd.DataFrame(rows)


def summary(df):
    rows=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        re=df[(df.t>=lo-1)&(df.t<hi)].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
        for cond,m in [("equal_Re",re.mean()),*re.iterrows()]:
            rows.append(dict(condition=cond,lo=lo,hi=hi,gain_pct=100*m.gain/m.base,vs_nominal_pp=100*(m.gain-m.nominal)/m.base,
                             vs_direct_pp=100*(m.gain-m.direct)/m.base,orthogonal_pp=100*(m.gain-m.aligned)/m.base,
                             within_pp=100*m.wave/m.base,log_strength=m.log_strength,amplitude=m.amplitude))
    return pd.DataFrame(rows)


def train(arm,seed,d,dev,plan,chainsha):
    torch.manual_seed(seed)
    net=Waveform(arm).to(device="cuda",memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    bestfile,end,curvefile=paths(arm,seed)
    cfg=dict(seed=seed,arm=arm,steps=STEPS,source=sha(Path(__file__)),chain=chainsha,pool=d["pool"],
             schedule=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),params=sum(p.numel() for p in net.parameters()))
    first,best,seconds,curve=0,-np.inf,0.,[]
    if end.exists():
        ck=torch.load(end,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,seconds,curve=(ck[k] for k in ("step","best","seconds","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    clock=perf_counter();losses=[]
    for step in range(first+1,STEPS+1):
        ids=plan[step-1]
        v,_,_=net(d["x"][ids],*[p[ids] for p in d["potentials"]])
        loss=(v-d["e"][ids]).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(loss.detach()))
        if step%160==0:
            seconds+=perf_counter()-clock
            q=summary(assess(net,dev)).query('lo==21 and hi==200 and condition=="equal_Re"').iloc[0]
            curve.append(dict(step=step,seconds=seconds,gain=q.gain_pct,orthogonal=q.orthogonal_pp,loss=np.mean(losses)))
            if q.gain_pct>best:
                best=q.gain_pct;atomic_save(dict(config=cfg,step=step,model=net.state_dict(),best=best),bestfile)
            atomic_save(dict(config=cfg,step=step,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best,seconds=seconds,curve=curve),end)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("shape",seed,arm,step,round(q.gain_pct,3),round(q.orthogonal_pp,3),flush=True)
            losses.clear();clock=perf_counter()
    net.load_state_dict(torch.load(bestfile,map_location="cpu")["model"])
    for role,ds in (("fit",d),("dev",dev)):
        for act in (("normal","fixed","no_amplitude") if role=="dev" and arm=="shape" else ("normal",)):
            q=assess(net,ds,act);stem=ROOT/"results"/f"{TAG}_{arm}_{seed}_{role}_{act}"
            q.to_csv(str(stem)+".csv.gz",index=False);summary(q).to_csv(str(stem)+"_summary.csv",index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure();p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    a=p.parse_args()
    for seed in a.seeds:
        chain,hash_value=frozen(seed)
        d,dev=(prepare(seed,r,chain) for r in ("fit","dev"))
        re=np.array([c[2] for c in d["cases"]]);weights=np.array([1/(re==v).sum() for v in re]);weights/=weights.sum()
        rng=np.random.default_rng(seed+113)
        plan=[(rng.choice(len(re),16,p=weights)*10+rng.integers(0,10,16)).tolist() for _ in range(STEPS)]
        for arm in a.arms:train(arm,seed,d,dev,plan,hash_value)
