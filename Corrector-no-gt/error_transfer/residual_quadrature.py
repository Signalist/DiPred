"""Learn signed residual phase and carry its estimate across autonomous windows."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from flow import sha
from .full_residual_train import atomic_save
from .residual_change_data import expand, segments
from .residual_quadrature_data import R, TAG, carrier, data

ARMS=("phase","amplitude","reset")
STEPS=480
BATCH=8


def files(arm,seed,width):
    key=f"{TAG}_{arm}_w{width}_{seed}"
    store=R.parent/"weights"
    return store/(key+".pt"),store/(key+"_resume.pt"),R/(key+"_curve.csv")


class Readout(nn.Module):
    def __init__(self,width,arm):
        super().__init__()
        self.arm=arm
        # Both arms receive the full carrier and its quadrature in five-frame blocks.
        self.spatial=nn.Sequential(nn.Conv2d(40,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=2,dilation=2),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(width+4,width,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(width,16,1))
        self.level=nn.Conv2d(width,8,1)
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        nn.init.zeros_(self.level.weight)
        nn.init.zeros_(self.level.bias)

    def forward(self,x,wave,state,action="normal"):
        u,v=carrier(*wave.unbind(1))
        inputs=torch.cat((x,segments(u),segments(v)),1).flatten(1,2)
        z=self.spatial(inputs.contiguous(memory_format=torch.channels_last))
        if state is None or self.arm=="reset" or action=="reset":
            state=z.new_zeros(len(z),4,*z.shape[-2:])
        cmd=self.context(torch.cat((z,state),1)).unflatten(1,(4,4))
        # A rebase and a new proposal are learned together from the next true velocity.
        g,drive,scale,innovation=cmd.unbind(1)
        memory=g.sigmoid()*state+(1-g.sigmoid())*drive.tanh()
        coeff=(scale.tanh()*memory+innovation).tanh()
        a,b=(v.unsqueeze(2) for v in coeff.chunk(2,1))
        radius=(a.square()+b.square()+1.e-12).sqrt().clamp_min(1.)
        a,b=a/radius,b/radius
        if self.arm=="amplitude":
            # Both coefficient groups contribute to amplitude, with the same amplitude bound as the phase arm.
            amplitude=((a+b)/2**.5)*u
        else:
            amplitude=(a*u+b*v)
            if action=="no_phase":amplitude=a*u
            elif action=="reverse":amplitude=a*u-b*v
        return expand(self.level(z).unflatten(1,(2,4)))+amplitude,memory,(a,b)


def build(width,arm,seed):
    torch.manual_seed(seed)
    return Readout(width,arm).to(device="cuda",memory_format=torch.channels_last)


def write_results(rows,stem):
    rows.to_csv(R/(stem+".csv.gz"),index=False)
    out=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        d=rows[(rows.t>=lo-1)&(rows.t<hi)].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean()
        for cond,v in [("equal_Re",d.mean()),*d.iterrows()]:
            out.append(dict(lo=lo,hi=hi,condition=cond,gain_pct=100*v.gain/v.base,
                            wave_pp=100*v.wave_gain/v.base,change_pct=100*(1-v.change_mse/v.change_power),
                            alternate_pp=100*(v.gain-v.alternate)/v.base,
                            phase_rms=v.phase_power**.5,amplitude_rms=v.amp_power**.5))
    table=pd.DataFrame(out);table.to_csv(R/(stem+"_summary.csv"),index=False)
    return table


@torch.inference_mode()
def measure(net,ds,action="normal"):
    rows=[]
    def m(x):return x.mean((1,2,3,4))
    def gain(pred,target):return m(2*pred*target-pred.square())
    for ix in torch.arange(len(ds["x"]),device="cuda").split(8):
        state=alt_state=None
        for j in range(10):
            x,w,y=(ds[n][ix,j].float() for n in ("x","wave","truth"))
            v,state,(a,b)=net(x,w,state)
            wv=v-v.mean(2,keepdim=True)
            alt,alt_state,_=net(x,w,alt_state,action) if action!="normal" else (v,state,(a,b))
            stats=torch.stack((m(y.square()),gain(v,y),gain(wv,y),m((y-v).diff(dim=2).square()),m(y.diff(dim=2).square()),
                               gain(alt,y),m(b.square()),m(a.square())),1).tolist()
            for i,items in zip(ix.tolist(),stats):
                f,o,c=ds["config"]["cases"][i]
                labels=("base","gain","wave_gain","change_mse","change_power","alternate","phase_power","amp_power")
                rows.append(dict(file=f,origin=o,condition=c,t=j*20,**dict(zip(labels,items))))
    return pd.DataFrame(rows)


def measure_main(rows):
    d=rows.query("t>=20").groupby(["condition","file"])[["base","gain","wave_gain"]].mean().groupby(level=0).mean().mean()
    return 100*d.gain/d.base,100*d.wave_gain/d.base


def train(arm,seed,width,ds,dev,schedule):
    net=build(width,arm,seed)
    saved,resume,curve_file=files(arm,seed,width)
    cfg=dict(arm=arm,seed=seed,width=width,params=sum(p.numel() for p in net.parameters()),
             source=sha(Path(__file__)),pool=ds["config"]["pool"],cache=ds["config"]["source"],steps=STEPS,
             schedule=hashlib.sha256(json.dumps(schedule).encode()).hexdigest())
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    first,best,seconds,curve=0,-np.inf,0.,[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu");assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sch.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
        first,best,seconds,curve=(ck[k] for k in ("step","best","seconds","curve"))
    started=perf_counter();losses=[]
    for i in range(first+1,STEPS+1):
        ids,j=schedule[i-1]
        state=None
        if j:
            with torch.no_grad():
                _,state,_=net(ds["x"][ids,j-1].float(),ds["wave"][ids,j-1].float(),None)
        opt.zero_grad(set_to_none=True);loss=0.
        for t in range(j,j+3):
            x,w,y=(ds[k][ids,t].float() for k in ("x","wave","truth"))
            pred,state,_=net(x,w,state)
            e=pred-y
            loss=loss+(e.square().mean()+.25*segments(e).diff(dim=2).square().mean())/3
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step();losses.append(float(loss.detach()))
        if i%160==0:
            seconds+=perf_counter()-started
            q,w=measure_main(measure(net,dev))
            curve.append(dict(step=i,seconds=seconds,dev=q,wave_pp=w,train_loss=np.mean(losses)))
            if q>best:
                best=q;atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best),saved)
            atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best,seconds=seconds,curve=curve,
                            optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curve_file,index=False)
            print(seed,arm,width,i,q,w,flush=True)
            losses.clear();started=perf_counter()
    net.load_state_dict(torch.load(saved,map_location="cpu")["model"]);net.eval()
    for role,data_ in (("fit",ds),("dev",dev)):
        acts=("normal","no_phase","reverse","reset") if role=="dev" and arm=="phase" else ("normal",)
        for action in acts:
            write_results(measure(net,data_,action),f"{TAG}_{arm}_w{width}_{seed}_{role}_{action}")


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser();p.add_argument("--width",type=int,default=12)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);a=p.parse_args()
    for s in a.seeds:
        train_ds,dev=(data(r,s) for r in ("fit","dev"))
        cond=np.array([c[2] for c in train_ds["config"]["cases"]])
        p=np.array([1/(cond==v).sum() for v in cond]);p/=p.sum()
        rng=np.random.default_rng(s+4143)
        schedule=[(rng.choice(len(cond),BATCH,p=p).tolist(),int(rng.integers(0,8))) for _ in range(STEPS)]
        for arm in a.arms:train(arm,s,a.width,train_ds,dev,schedule)
