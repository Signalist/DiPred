"""Learn a spatial state from one measured prefix and advance it to physical five-frame leads."""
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

from flow import CHECKPOINT, sha
from .data import ROOT, Episodes, groups
from .full_residual_train import atomic_save
from .residual_change import dataset
from .simple_res_dynamics import SCALE

TAG = "prefix_state"
ARMS = ("ordered", "unordered", "endpoints", "mean", "static_clock", "unpaired_loss")
STEPS = 640
PAIRS = 8


def files(arm, seed, width):
    stem = f"{TAG}_{arm}_w{width}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), ROOT/"results"/(stem+"_curve.csv")


def prefix_fields(prefix, center, std, mode):
    mean = prefix.mean(2, keepdim=True)
    z = (prefix-mean)/SCALE
    last = z[:, :, -1]
    if mode == "unordered":
        # One canonical permutation of complete vector fields. Each frame's spatial structure survives.
        order = prefix.square().mean((1,3,4)).argsort(dim=1)
        z = z.gather(2, order[:,None,:,None,None].expand_as(z))
    elif mode in ("mean", "endpoints"):
        z = torch.zeros_like(z)
        if mode == "mean":
            last = torch.zeros_like(last)
    elif mode == "reverse":
        z = z.flip((2,))
    return torch.cat((((mean-center)/std).squeeze(2), last, z.flatten(1,2)),1)


class PrefixState(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.width = width
        norm = torch.load(CHECKPOINT, map_location="cpu")["normalization"]
        for k in ("mean", "std"):
            self.register_buffer(k, norm[k].reshape(1,2,1,1,1))
        self.encoder = nn.Sequential(nn.Conv2d(44,width,3,padding=1), nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=2,dilation=2), nn.SiLU())
        self.spatial = nn.Sequential(nn.Conv2d(width,width,5,padding=2), nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=1))
        self.initial = nn.Conv2d(width,width,1)
        # Rates have units radians or log attenuation per five physical frames.
        self.frequency = nn.Parameter(torch.linspace(.07,.95,width//2))
        self.log_decay = nn.Parameter(torch.full((width//2,),-4.))
        self.local = nn.Sequential(nn.Conv2d(10,width,3,padding=1), nn.SiLU())
        self.readout = nn.Sequential(nn.Conv2d(2*width,width,3,padding=1), nn.SiLU(),
                                     nn.Conv2d(width,width,3,padding=2,dilation=2), nn.SiLU(), nn.Conv2d(width,2,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def encode(self, prefix, mode=None):
        u=prefix_fields(prefix,self.mean,self.std,mode or self.arm)
        z=self.encoder(u.contiguous(memory_format=torch.channels_last))
        coarse=F.interpolate(self.spatial(F.avg_pool2d(z,4)),size=z.shape[-2:],mode="bilinear",align_corners=False)
        return self.initial(z+coarse)

    def forward(self, state, current, window):
        n,c,t,h,w=current.shape
        lead=torch.arange(1,t+1,device=state.device,dtype=state.dtype)[None,:]
        time=4*window.to(state.dtype).reshape(n,1)+lead
        clock=time if self.arm!="static_clock" else torch.ones_like(time)
        phase=clock[:,:,None]*self.frequency
        damp=torch.exp(-clock[:,:,None]*F.softplus(self.log_decay))
        cos,sin=((damp*f)[...,None,None] for f in (phase.cos(),phase.sin()))
        a,b=(part.unsqueeze(1) for part in state.chunk(2,1))
        at_time=torch.cat((a*cos-b*sin,a*sin+b*cos),2).flatten(0,1)
        age=(1/(1+time/4))[:,None,:,None,None].expand(n,1,t,h,w)
        within=(lead/t)[:,None,:,None,None].expand(n,1,t,h,w)
        x=torch.cat((current,age,within),1).transpose(1,2).reshape(n*t,c+2,h,w)
        context=self.local(x.contiguous(memory_format=torch.channels_last))
        pred=self.readout(torch.cat((context,at_time),1))
        return pred.reshape(n,t,2,h,w).transpose(1,2)


def build(arm, seed, width):
    if width < 2 or width%2:
        raise ValueError("width must be positive and even")
    torch.manual_seed(seed)
    return PrefixState(width,arm).to(device="cuda")


def prepare(ds, seed, role):
    d=dataset(seed,role)
    cases=ds.cases(200,role,seed)
    assert [(r["file"],r["start"],r["re"]) for r in cases]==[tuple(v) for v in d["config"]["episodes"]]
    pre=torch.cat([ds.load(b,0) for b in groups(cases,16)])
    norm=torch.load(CHECKPOINT,map_location="cpu")["normalization"]
    mean,std=(norm[k].to(pre).reshape(1,2,1,1,1) for k in ("mean","std"))
    h=pre.unflatten(2,(4,5)).mean(3)
    assert torch.allclose((h-mean)/std,d["x"][:,0,:2],atol=1e-5,rtol=1e-4)
    return dict(d,prefix=pre,cases=cases)


def plan(cases,seed):
    frame=pd.DataFrame(cases).reset_index()
    members=[g["index"].to_numpy() for _,g in frame.groupby("file")]
    levels=np.array([cases[ids[0]]["re"] for ids in members])
    prob=np.array([1/(levels==v).sum() for v in levels]);prob/=prob.sum()
    rng=np.random.default_rng(seed+9781)
    result=[]
    for _ in range(STEPS):
        files_chosen=rng.choice(len(members),PAIRS,p=prob)
        pairs=[rng.choice(members[i],2,replace=False).tolist() for i in files_chosen]
        result.append((pairs,rng.integers(0,10,PAIRS).tolist()))
    return result


def macro(frame):
    fields=["base","gain","wave_gain","delta_energy","delta_loss","contrast_energy","contrast_loss","swap_gain","reverse_gain"]
    rows=[]
    for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
        f=frame[(frame.t>=lo-1)&(frame.t<hi)].groupby(["condition","file"])[fields].mean()
        re=f.groupby(level=0).mean()
        for cond,v in [("equal_Re",re.mean()),*re.iterrows()]:
            rows.append(dict(condition=cond,lo=lo,hi=hi,gain_pct=100*v.gain/v.base,wave_pp=100*v.wave_gain/v.base,
                             within_change_r2=100*(1-v.delta_loss/v.delta_energy),
                             origin_contrast_r2=100*(1-v.contrast_loss/v.contrast_energy),
                             same_file_swap_pp=100*(v.gain-v.swap_gain)/v.base,reverse_pp=100*(v.gain-v.reverse_gain)/v.base))
    return pd.DataFrame(rows)


@torch.inference_mode()
def assess(net,d,interventions=True):
    cases=d["cases"]
    partner=np.empty(len(cases),dtype=int)
    for ids in pd.DataFrame(cases).groupby("file").indices.values():
        partner[ids]=np.roll(ids,1)
    gain=lambda z,y:(2*z*y-z.square()).mean((1,2,3,4))
    power=lambda z:z.square().mean((1,2,3,4))
    encoded=torch.cat([net.encode(z) for z in d["prefix"].split(16)])
    reverse=encoded
    if interventions and net.arm=="ordered":
        reverse=torch.cat([net.encode(z,"reverse") for z in d["prefix"].split(16)])
    rows=[]
    for j in range(10):
        outs=[]
        swap=[]
        rev=[]
        for ids in torch.arange(len(cases),device="cuda").split(16):
            x=d["x"][ids,j]
            win=torch.full_like(ids,j)
            v=net(encoded[ids],x,win)
            outs.append(v)
            swap.append(net(encoded[partner[ids.cpu().numpy()]],x,win) if interventions else v)
            rev.append(net(reverse[ids],x,win) if reverse is not encoded else v)
        v=torch.cat(outs);e=d["e"][:,j]
        step=v.diff(dim=2);true_step=e.diff(dim=2)
        contrast=v-v[partner];true_contrast=e-e[partner]
        terms=torch.stack((d["mse"][:,j],gain(v,e),gain(v-v.mean(2,keepdim=True),e),power(true_step),
                           power(step-true_step),power(true_contrast),power(contrast-true_contrast),
                           gain(torch.cat(swap),e),gain(torch.cat(rev),e)),1).cpu().tolist()
        for c,values in zip(cases,terms):
            rows.append(dict(file=c["file"],condition=c["re"],origin=c["start"],t=20*j,
                             **dict(zip(("base","gain","wave_gain","delta_energy","delta_loss","contrast_energy",
                                         "contrast_loss","swap_gain","reverse_gain"),values))))
    return pd.DataFrame(rows)


def fit(arm,seed,width,d,dev,schedule):
    net=build(arm,seed,width)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00004)
    best_path,end,curve_path=files(arm,seed,width)
    cfg=dict(source=sha(Path(__file__)),seed=seed,width=width,arm=arm,pool=d["config"]["pool"],
             prefix_bytes_sha256=hashlib.sha256(d["prefix"].cpu().numpy().tobytes()).hexdigest(),
             schedule=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),steps=STEPS,
             parameters=sum(p.numel() for p in net.parameters()))
    first,best,seconds,curve=0,-np.inf,0.,[]
    if end.exists():
        ck=torch.load(end,map_location="cpu")
        assert ck["config"]==cfg
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
        first,best,seconds,curve=(ck[k] for k in ("step","best","seconds","curve"))
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
    clock=perf_counter();losses=[]
    for i in range(first+1,STEPS+1):
        pairs,windows=schedule[i-1]
        ids=torch.tensor(pairs,device="cuda").flatten()
        win=torch.tensor(windows,device="cuda").repeat_interleave(2)
        x,y=d["x"][ids,win],d["e"][ids,win]
        z=net(net.encode(d["prefix"][ids]),x,win)
        error=z-y
        level=error.square().mean()
        contrast=(error[::2]-error[1::2]).square().mean()
        loss=level if arm=="unpaired_loss" else .5*level+.25*contrast+.25*error.diff(dim=2).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();sched.step();losses.append(float(level.detach()))
        if i%160==0:
            seconds+=perf_counter()-clock
            measured=macro(assess(net,dev,False)).query('condition=="equal_Re" and lo==21 and hi==200').iloc[0]
            score=measured.gain_pct
            curve.append(dict(step=i,seconds=seconds,train_mse=np.mean(losses),dev_gain=score,wave_pp=measured.wave_pp))
            if score>best:
                best=score;atomic_save(dict(config=cfg,model=net.state_dict(),step=i,best=best),best_path)
            atomic_save(dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                             step=i,best=best,seconds=seconds,curve=curve,rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all()),end)
            pd.DataFrame(curve).to_csv(curve_path,index=False)
            print(seed,arm,width,i,round(score,4),round(measured.wave_pp,4),flush=True)
            losses.clear();clock=perf_counter()
    net.load_state_dict(torch.load(best_path,map_location="cpu")["model"])
    for role,data in (("fit",d),("dev",dev)):
        df=assess(net,data)
        stem=f"{TAG}_{arm}_w{width}_{seed}_{role}"
        df.to_csv(ROOT/"results"/(stem+".csv.gz"),index=False)
        macro(df).to_csv(ROOT/"results"/(stem+"_summary.csv"),index=False)


if __name__=="__main__":
    from reliability.backbone import configure
    configure()
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--width",type=int,default=12)
    args=p.parse_args()
    tr,va=(Episodes("dipred",role) for role in ("fit","dev"))
    for seed in args.seeds:
        d,dev=prepare(tr,seed,"fit"),prepare(va,seed,"dev")
        schedule=plan(d["cases"],seed)
        for arm in args.arms:fit(arm,seed,args.width,d,dev,schedule)
