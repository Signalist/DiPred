"""Learn signed five-frame residuals from causal fields and the already computed denoising representation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import sha
from .data import ROOT
from .decoder_residual_data import ARMS, TAG, paths as input_paths
from .full_residual_train import atomic_save

STEPS = 480
BATCH = 16


class DecoderReadout(nn.Module):
    def __init__(self, width, center, std):
        super().__init__()
        self.register_buffer("center",center.reshape(2,48,1,1))
        self.register_buffer("std",std.reshape(2,48,1,1))
        self.embed = nn.Sequential(nn.Conv2d(48,width,1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(32,width,3,padding=1), nn.SiLU())
        self.spatial = nn.Sequential(nn.Conv2d(3*width,width,3,padding=1), nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=2,dilation=2), nn.SiLU())
        self.out = nn.Conv2d(2*width,8,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, stages):
        stages=(stages-self.center)/self.std
        encoded=self.embed(stages.flatten(0,1).contiguous(memory_format=torch.channels_last))
        early,late=encoded.unflatten(0,(len(x),2)).unbind(1)
        high=self.context(x.contiguous(memory_format=torch.channels_last))
        joined=torch.cat((F.avg_pool2d(high,2),late,late-early),1)
        low=self.spatial(joined)
        propagated=F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(torch.cat((high,propagated),1)).unflatten(1,(2,4))


def paths(arm, seed, width):
    stem=f"{TAG}_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"),ROOT/"weights"/(stem+"_resume.pt"),ROOT/"results"/(stem+"_curve.csv")


def build(width, seed, center, scale):
    torch.manual_seed(seed)
    return DecoderReadout(width,center,scale).to(device="cuda",memory_format=torch.channels_last)


def data(role,seed):
    cache,manifest=input_paths(role,seed)
    meta=json.loads(manifest.read_text())
    assert sha(cache)==meta["sha256"]
    dataset=torch.load(cache,map_location="cpu")
    assert json.loads(json.dumps(dataset["config"]))==meta["config"]
    tensors={k:v.flatten(0,1).cuda() for k,v in dataset.items() if torch.is_tensor(v)}
    return dict(tensors,config=dataset["config"],hash=meta["sha256"])


def normalization(v):
    # Match reference distributions by source data only. The same normalized 48 channels enter every arm.
    count=0;total=ss=0.
    for c in v.split(96):
        x=c.float()
        count+=x.size(0)*x.size(-2)*x.size(-1)
        total=total+x.sum((0,3,4))
        ss=ss+x.square().sum((0,3,4))
    mu=total/count
    sig=(ss/count-mu.square()).clamp_min(1.e-6).sqrt()
    return mu[None,:,:,None,None],sig[None,:,:,None,None]


def summarize(df):
    out=[]
    for lo,hi in ((1,20),(21,40),(41,80),(21,200),(161,200)):
        by=(df[(df.t>=lo-1)&(df.t<hi)].groupby(["condition","file"]).mean(numeric_only=True).groupby(level=0).mean())
        for cond,v in [("equal_Re",by.mean()),*by.iterrows()]:
            out.append(dict(lo=lo,hi=hi,condition=cond,gain_pct=100*v.gain/v.base,wave_pp=100*v.wave/v.base,
                            change_r2=100*(1-v.change_mse/v.change_energy),same_file_change_r2=100*(1-v.swap_change_mse/v.change_energy),
                            same_file_swap_pp=100*(v.gain-v.swap_gain)/v.base,
                            large_change_alignment=v.sign_large/v.large_weight))
    return pd.DataFrame(out)


@torch.inference_mode()
def assess(net,d,arm,swap=False):
    results=[]
    cases=d["config"]["cases"]
    partner=np.arange(len(cases))
    col=pd.DataFrame(cases,columns=["file","start","re"])
    for group in col.groupby("file").indices.values():
        partner[group]=np.roll(group,1)
    def m(a):
        return a.mean((1,2,3,4))
    def gain(v,e):
        return m(2*v*e-v.square())
    for ids in torch.arange(len(d["x"]),device="cuda").split(24):
        y=d["residual"][ids]
        x=d["x"][ids].float()
        h=d[arm][ids].float()
        pred=net(x,h)
        alt=net(x,d[arm][torch.as_tensor(partner,device="cuda")[ids//10]*10+(ids%10)].float()) if swap else pred
        delta=y.diff(dim=2);dv=pred.diff(dim=2)
        weights=delta.square()
        weights=weights*(weights>=weights.mean((1,2,3,4),keepdim=True))
        vals=torch.stack((d["base"][ids], gain(pred,y),gain(pred-pred.mean(2,keepdim=True),y),m(delta.square()),
                          m((dv-delta).square()),m((alt.diff(dim=2)-delta).square()),gain(alt,y),
                          m(weights*((delta*dv)>0)),m(weights)),1).tolist()
        for i,(base,improvement,wave,energy,err,swap_err,swap_gain,large_sign,weight) in zip(ids.tolist(),vals):
            f,o,re=cases[i//10]
            results.append(dict(file=f,origin=o,condition=re,t=20*(i%10),base=base,gain=improvement,wave=wave,
                                change_energy=energy,change_mse=err,swap_change_mse=swap_err,swap_gain=swap_gain,
                                sign_large=large_sign,large_weight=weight))
    return pd.DataFrame(results)


def loss(pred,y):
    err=pred-y
    return err.square().mean()+.5*err.diff(dim=2).square().mean()


def train(seed,width,arm,fit,dev,schedule):
    center,scale=normalization(fit[arm])
    net=build(width,seed,center,scale)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00003)
    chosen,resume,curvefile=paths(arm,seed,width)
    cfg=dict(seed=seed,width=width,arm=arm,source=sha(Path(__file__)),fit=fit["hash"],dev=dev["hash"],
             pool=fit["config"]["pool"],params=sum(p.numel() for p in net.parameters()),steps=STEPS,
             plan=hashlib.sha256(json.dumps(schedule).encode()).hexdigest())
    first,best,seconds,curve=0,-np.inf,0.,[]
    if resume.exists():
        state=torch.load(resume,map_location="cpu")
        assert state["config"]==cfg
        net.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);sch.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
        first,best,seconds,curve=(state[k] for k in ("step","best","seconds","curve"))
    t=perf_counter();losses=[]
    for i in range(first+1,STEPS+1):
        idx=schedule[i-1]
        pred=net(fit["x"][idx].float(),fit[arm][idx].float())
        value=loss(pred,fit["residual"][idx])
        opt.zero_grad(set_to_none=True);value.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step();losses.append(float(value.detach()))
        if i%160==0:
            seconds+=perf_counter()-t
            v=summarize(assess(net,dev,arm)).query('condition=="equal_Re" and lo==21 and hi==200').iloc[0]
            score=v.gain_pct
            curve.append(dict(step=i,loss=np.mean(losses),seconds=seconds,dev_gain=score,wave=v.wave_pp,change_r2=v.change_r2))
            if score>best:
                best=score;atomic_save(dict(config=cfg,step=i,best=best,model=net.state_dict()),chosen)
            atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best,seconds=seconds,curve=curve,
                             optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),resume)
            pd.DataFrame(curve).to_csv(curvefile,index=False)
            print("decoder",seed,arm,width,i,score,v.wave_pp,v.change_r2,flush=True)
            losses.clear();t=perf_counter()
    net.load_state_dict(torch.load(chosen,map_location="cpu")["model"])
    for kind,d in (("fit",fit),("dev",dev)):
        f=assess(net,d,arm,swap=kind=="dev");stem=ROOT/"results"/f"{TAG}_{arm}_w{width}_{seed}_{kind}"
        f.to_csv(str(stem)+".csv.gz",index=False);summarize(f).to_csv(str(stem)+"_summary.csv",index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--width",type=int,default=16)
    a=p.parse_args()
    for seed in a.seeds:
        fit,dev=(data(r,seed) for r in ("fit","dev"))
        groups=np.array([v[2] for v in fit["config"]["cases"]])
        weight=np.array([1/(groups==g).sum() for g in groups]);weight/=weight.sum()
        rng=np.random.default_rng(seed+2677)
        schedule=[(10*rng.choice(len(groups),BATCH,p=weight)+rng.integers(0,10,BATCH)).tolist() for _ in range(STEPS)]
        for arm in a.arms:train(seed,a.width,arm,fit,dev,schedule)
