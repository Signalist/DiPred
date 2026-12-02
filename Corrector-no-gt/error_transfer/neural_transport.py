"""A recurrent spatial state for the time-varying residual of a frozen, corrected DiPred."""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .components import components
from .data import Episodes, ROOT, groups
from .lag_filter import derivative_enabled
from .metrics import record
from .refinement_response import Path as Strong, seeds_for
from wake_audit.evaluate import configure
from .vortex_state import VortexState

MODES = ("ordered","unordered","reset","initial_only","independent","constant_carry")
HIDDEN = 16


def asset(mode, seed, reserve=False, family="neural_transport"):
    split="_reserve" if reserve else ""
    return ROOT / "weights" / f"{family}_{mode}_s{seed}{split}.pt"


def calibration_groups(rows):
    return sorted({r["re"] for r in rows})[1::3]


def pooled(a):
    return F.avg_pool2d(a,2,2)


def segments(sequence):
    """Four ordered five-frame measurements with level and signed change."""
    blocks=sequence.reshape(len(sequence),2,4,5,32,64)
    mean=blocks.mean(3)
    delta=blocks[:,:,:,3:].mean(3)-blocks[:,:,:,:2].mean(3)
    return torch.cat((mean,delta),1).transpose(1,2)


class ResidualTransport(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial=nn.Sequential(nn.Conv2d(12,HIDDEN,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(HIDDEN,HIDDEN,3,padding=1),nn.Tanh())
        self.drive=nn.Sequential(nn.Conv2d(20,HIDDEN,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(HIDDEN,HIDDEN,3,padding=1),nn.SiLU())
        self.transition=nn.Conv2d(2*HIDDEN,HIDDEN+3,3,padding=1)
        self.read=nn.Sequential(nn.Conv2d(2*HIDDEN,HIDDEN,3,padding=1),nn.SiLU(),
                                nn.Conv2d(HIDDEN,10,1))
        nn.init.normal_(self.read[-1].weight,std=.004)
        nn.init.zeros_(self.read[-1].bias)
        y,x=torch.meshgrid(torch.linspace(-1,1,16),torch.linspace(-1,1,32),indexing="ij")
        self.register_buffer("grid",torch.stack([x,y],-1))
        self.register_buffer("unit",torch.tensor([2/31,2/15]).view(1,2,1,1))

    def prepare(self,x,mode):
        avg=x.mean(2,keepdim=True)
        speed=x.square().sum(1).mean((1,2,3)).sqrt().clamp_min(1e-6)
        ac=(x-avg).square().mean((2,3,4),keepdim=True).sqrt().clamp_min(1e-4)
        v=(x-avg)/ac
        if mode=="unordered":
            v=v.sort(2).values
        parts=segments(v)
        # Only observations initialize this state. The mean supplies geometry
        # and scaling, while signed temporal changes initialize the motion.
        initial=torch.cat((parts[:,:,0:2].reshape(len(x),8,32,64),
                           parts[:,-1,2:4],avg[:,:,0]/speed[:,None,None,None]),1)
        state=self.initial(pooled(initial))
        motion=pooled(avg[:,:,0])*(5*.02/(2*.003421664))
        motion=torch.stack((motion[:,0],-motion[:,1]),1).clamp(-5,5)
        return dict(mean=avg,ac=ac,speed=speed,state=state,motion=motion,observed=parts)

    def forward(self,context,state,h,b,p,t,mode,action="full"):
        n=len(h)
        mu=context["mean"]
        ac=context["ac"]
        def encode(z):
            z=(z-mu)/ac
            if mode=="unordered" or action=="erase_order":
                z=z.sort(2).values
            return segments(z.clamp(-12,12))
        if mode=="initial_only" and t>0:
            hp=bp=pp=context["observed"]
        else:
            hp,bp,pp=encode(h),encode(b),encode(p)
        if mode=="reset" or action=="reset":
            state=context["state"]
        geometry=mu[:,:,0]/context["speed"][:,None,None,None]
        amplitude=(ac[:,:,0].expand(-1,-1,32,64)/context["speed"][:,None,None,None]).clamp(0,2)
        unit=torch.ones_like(geometry[:,:1])
        offsets=[]
        for j in range(4):
            if mode=="independent":
                state=context["state"]
            observed=context["observed"][:,j,:2]
            lead=(t+5*j+2.5)/(80+t+5*j+2.5)
            f=torch.cat((hp[:,j],bp[:,j],pp[:,j],observed,geometry,amplitude,unit*lead,unit*(j/3)),1)
            drive=self.drive(pooled(f))
            transition=self.transition(torch.cat((state,drive),1))
            innovation=torch.tanh(transition[:,:HIDDEN])
            offset=transition[:,HIDDEN:HIDDEN+2].tanh()*1.5
            pos=self.grid[None]-((context["motion"]+offset)*self.unit).permute(0,2,3,1)
            moved=F.grid_sample(state,pos,mode="bilinear",padding_mode="border",align_corners=True)
            retain=torch.sigmoid(transition[:,HIDDEN+2:HIDDEN+3]+1)
            if mode=="constant_carry" or action=="constant_carry":
                retain=retain*0+.7
            state=retain*moved+(1-retain)*innovation
            offsets.append(self.read(torch.cat((state,drive),1)))
        raw=torch.stack(offsets,2).reshape(n,2,5,4,16,32).transpose(2,3).reshape(n,40,16,32)
        raw=F.interpolate(raw,size=(32,64),mode="bilinear",align_corners=False).reshape_as(h)
        raw=raw.tanh()*ac
        # The new operator has exactly zero temporal mean at every velocity
        # component and grid site. Background supervision cannot improve it.
        delta=raw-raw.mean(2,keepdim=True)
        if action in ("plus","minus","energy"):
            wave=p-p.mean(2,keepdim=True)
            norm=wave.square().sum((2,3,4),keepdim=True).clamp_min(1e-15)
            u=delta-wave*((delta*wave).sum((2,3,4),keepdim=True)/norm)
            if action=="energy":
                delta=wave*((1+u.square().sum((2,3,4),keepdim=True)/norm).sqrt()-1)
            else:
                delta=u if action=="plus" else -u
        return state,delta


class NeuralPath:
    def __init__(self,net,mode):
        self.base=Strong()
        self.net=net
        self.mode=mode

    def begin(self,x,horizon,exclude=None):
        strong=self.base.strong
        with torch.no_grad():
            matched=strong.base.system.bg.templates.context(x,exclude)
            strong.initialize(x,matched,horizon)
        self.ctx=self.net.prepare(x,self.mode)
        self.state=self.ctx["state"]

    def step(self,t,seeds=None,action="full"):
        strong=self.base.strong
        h=strong.h
        if torch.is_grad_enabled() and h.requires_grad:
            if seeds is not None:raise ValueError("training uses the historical zero-start path")
            b=derivative_enabled(strong.base.system,h)
        else:
            b,_=self.base.native.draw(h,seeds)
        p=strong.step(t,b,self.base.gains)[0]
        self.state,delta=self.net(self.ctx,self.state,h,b,p,t,self.mode,action)
        if t==0 or (action=="early" and t>=40):
            v=p
        else:
            v=p+delta
        strong.h=v.contiguous()
        return v,p,b,delta


def train_loss(v,p,y,ac):
    # The field objective keeps the full remaining error. A small five-frame
    # difference objective separately supervises evolution of the signed error.
    scale=ac.clamp_min(.003)
    e=(v-y)/scale
    change=e[:,:,5:]-e[:,:,:-5]
    return e.square().mean()+.12*change.square().mean()


def sample_batch(ds,by_re,rng,n,required):
    rows=[]
    re_values=list(by_re)
    for _ in range(n):
        candidates=by_re[re_values[rng.integers(len(re_values))]]
        allowed=[r for r in candidates if r["frames"]>=20+required]
        if not allowed:
            allowed=[r for group in by_re.values() for r in group if r["frames"]>=20+required]
        row=allowed[rng.integers(len(allowed))]
        start=int(rng.integers(row["frames"]-20-required+1))
        rows.append(dict(row,start=start))
    return rows


def fit(mode,seed,steps,batch_size,reserve=False,family="neural_transport"):
    torch.manual_seed(seed)
    net=(VortexState() if family=="vortex_state" else ResidualTransport()).cuda()
    path=NeuralPath(net,mode)
    data=Episodes("dipred","fit")
    by_re={}
    reserved=calibration_groups(data.rows) if reserve else []
    training=[r for r in data.rows if r["re"] not in reserved]
    for r in training:
        by_re.setdefault(r["re"],[]).append(r)
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=1.2e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=2e-4)
    started=time.perf_counter()
    avg=[]
    for it in range(steps):
        start_window=int(rng.choice([1,1,1,2,2,3,4,5,7,9,13,18]))
        horizon=20*(start_window+2)
        rows=sample_batch(data,by_re,rng,batch_size,horizon)
        seq=data.load(rows,horizon)
        x=seq[:,:,:20].contiguous()
        exc=[r["group"] for r in rows]
        if start_window==1:
            # Keep a differentiable path to the state initialized from X0.
            path.begin(x,horizon,exc)
            path.step(0)
        else:
            with torch.no_grad():
                path.begin(x,horizon,exc)
                for t in range(0,20*start_window,20):
                    path.step(t)
        loss=0
        for t in (20*start_window,20*(start_window+1)):
            v,p,_,_=path.step(t)
            y=seq[:,:,20+t:40+t]
            objective=train_loss(v,p,y,path.ctx["ac"])
            if family=="vortex_state":
                objective=objective+.15*net.state_loss(y,p,path.ctx)
            loss=loss+objective/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
        avg.append(float(loss.detach()))
        if (it+1)%50==0 or it+1==steps:
            print(family,mode,seed,it+1,"loss",np.mean(avg),"s",round(time.perf_counter()-started,1),flush=True)
            avg.clear()
    torch.save(dict(state=net.state_dict(),mode=mode,seed=seed,steps=steps,batch=batch_size,
                    seconds=time.perf_counter()-started,source_files=[r["file"] for r in training],calibration_re=reserved,
                    horizon_blocks=[1,2,3,4,5,7,9,13,18],paired_physical_windows=2),asset(mode,seed,reserve,family))


@torch.inference_mode()
def score(mode,seed,horizon,actions,noise=None,family="neural_transport"):
    net=(VortexState() if family=="vortex_state" else ResidualTransport()).cuda().eval()
    net.load_state_dict(torch.load(asset(mode,seed,family=family),map_location="cuda")["state"])
    mover=NeuralPath(net,mode)
    ds=Episodes("dipred","dev")
    rows=ds.cases(horizon,"dev")
    basis=torch.load(ROOT/"weights/gain_bank_dipred.pt",map_location="cuda")["basis"][:,:2].contiguous()
    for action in actions:
        out=[]
        for batch in groups(rows,5):
            seq=ds.load(batch,horizon)
            x=seq[:,:,:20].contiguous()
            mover.begin(x,horizon)
            last_y=last_v=x[:,:,-1]
            for t in range(0,horizon,20):
                v,p,b,delta=mover.step(t,seeds_for(batch,noise,t),action)
                if not torch.isfinite(v).all():raise FloatingPointError((mode,t))
                y=seq[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                z=v-p
                extra=torch.stack(((p-y).square().mean((1,2,3,4)),((y-p)*z).mean((1,2,3,4)),
                                   z.square().mean((1,2,3,4)),z.mean(2).abs().flatten(1).amax(1)),1).tolist()
                for row,stats,comp in zip(out[-len(batch):],extra,components(x,y,v,basis,last_y,last_v)):
                    row.update(comp,action=action,strong_mse_on_current=stats[0],signed_work=stats[1],
                               increment_energy=stats[2],max_abs_dc=stats[3],sample_seed=noise)
                last_y,last_v=y[:,:,-1],v[:,:,-1]
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        dst=ROOT/"results/matched"/f"{family}_dev_{horizon}_s{seed}_{tag}_{mode}_{action}.csv.gz"
        df.to_csv(dst,index=False)
        for lo,hi in [(21,80),(21,200),(1,200),(161,200),(1,horizon)]:
            selected=df[(df.t>=lo-1)&(df.t<hi)].groupby(["condition","file"]).mse.mean().groupby("condition").mean()
            print("development",mode,action,lo,hi,float(selected.mean()),selected.to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["fit","score"])
    p.add_argument("--mode",choices=MODES,default="ordered")
    p.add_argument("--actions",nargs="+",choices=["full","reset","erase_order","constant_carry","early","plus","minus","energy"],default=["full"])
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--family",choices=["neural_transport","vortex_state"],default="neural_transport")
    p.add_argument("--reserve",action="store_true",help="withhold three source Reynolds groups for separate reliability fitting")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--noise",type=int)
    args=p.parse_args()
    configure("cuda")
    if args.task=="fit":fit(args.mode,args.seed,args.steps,args.batch,args.reserve,args.family)
    else:score(args.mode,args.seed,args.horizon,args.actions,args.noise,args.family)
