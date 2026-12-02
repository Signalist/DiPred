"""Estimate the benefit of carrying a predicted error state using reserved source trajectories."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .components import components
from .data import Episodes, ROOT, groups
from .metrics import record
from .neural_transport import NeuralPath, ResidualTransport, asset
from .vortex_state import VortexState, derivatives
from wake_audit.evaluate import configure

KINDS=("carry","reset","half","fixed","lead","magnitude","conditioned","simple")
COLS={"fixed":[0],"lead":[0,1],"magnitude":[0,2],"simple":[0,1,2,3],"conditioned":list(range(8))}


def weights_path(family,seed):
    return ROOT/"weights"/f"carry_reliability_{family}_s{seed}.pt"


def pool(a):
    return F.avg_pool2d(a,4,4)


def features(ctx,state,reset,h,b,p,t):
    n=len(h)
    gap=(state-reset).square().mean(1,keepdim=True)
    power=(state.square()+reset.square()).mean(1,keepdim=True)
    inner=(state*reset).mean(1,keepdim=True)
    def direction(a):return a[:,:,-5:].mean(2)-a[:,:,:5].mean(2)
    def cos(a,b):
        u=pool((a*b).sum(1,keepdim=True))
        den=pool(a.square().sum(1,keepdim=True))*pool(b.square().sum(1,keepdim=True))
        return u/den.clamp_min(1e-15).sqrt()
    target=(8,16)
    def area(a):return F.adaptive_avg_pool2d(a,target)
    one=p.new_ones(n,1,*target)
    scale=ctx["ac"].mean(1).clamp_min(.001)
    speed=p.square().sum(1).mean((1,2,3)).clamp_min(1e-12).sqrt()
    spread=(p-p.mean(2,keepdim=True)).square().mean((1,2))[:,None]
    return torch.cat((one,one*(t/(80+t)),(1+area(gap)/(area(power)+1e-8)).log(),
                      one*(speed/.2).log()[:,None,None,None],2*area(inner)/(area(power)+1e-8),
                      cos(direction(h),direction(p)),cos(direction(b),direction(p)),
                      (1+pool(spread)/(scale.square()+1e-10)).log().clamp(max=4)),1)


class ReliabilityPath:
    def __init__(self,family,seed):
        self.family=family
        self.seed=seed
        raw=torch.load(asset("ordered",seed,reserve=True,family=family),map_location="cuda")
        self.trained=set(raw["source_files"])
        self.reserved=set(raw["calibration_re"])
        net=VortexState() if family=="vortex_state" else ResidualTransport()
        net=net.cuda().eval()
        net.load_state_dict(raw["state"])
        self.model=NeuralPath(net,"ordered")
        self.coeff={}

    def weight(self,kind,f):
        if kind in ("carry","reset","half"):
            return torch.ones_like(f[:,:1])*{"carry":1.,"reset":0.,"half":.5}[kind]
        z=f[:,COLS[kind]]
        c=self.coeff[kind]
        return torch.sigmoid((z*c["w"][None,:,None,None]).sum(1,keepdim=True))

    def begin(self,x,h,excluded=None):
        self.model.begin(x,h,excluded)

    def step(self,t,kind,diagnose=False):
        model=self.model
        old=model.base.strong
        h=old.h
        b,_=model.base.native.draw(h)
        p=old.step(t,b,model.base.gains)[0]
        if self.family=="vortex_state":
            reference=derivatives((h-model.ctx["mean"])/model.ctx["norm"])[:,:,-1]
        else:
            reference=model.ctx["state"]
        prev=model.state
        f=features(model.ctx,prev,reference,h,b,p,t)
        g=self.weight(kind,f)
        field=F.interpolate(g,size=prev.shape[-2:],mode="bilinear",align_corners=False)
        state=prev if t==0 else reference+field*(prev-reference)
        model.state,d=model.net(model.ctx,state,h,b,p,t,"ordered")
        v=p if t==0 else p+d
        old.h=v.contiguous()
        if diagnose and t:
            # Both counterfactuals share this single native draw, strong field,
            # stored incoming state and pre-window features. Training labels only.
            _,keep=model.net(model.ctx,prev,h,b,p,t,"ordered")
            _,reset=model.net(model.ctx,reference,h,b,p,t,"ordered")
            diff=keep-reset
            return v,p,f,g,p+reset,diff
        return v,p,f,g,None,None


@torch.inference_mode()
def collect(model,data,rows,horizon,calibration):
    mats=[]
    for batch in groups(rows,5):
        seq=data.load(batch,horizon)
        x=seq[:,:,:20].contiguous()
        model.begin(x,horizon,[r["group"] for r in batch] if calibration else None)
        if calibration and any(r["file"] in model.trained or r["re"] not in model.reserved for r in batch):
            raise ValueError("neural fit and reliability calibration overlap")
        policy=("carry","reset","half")[(int(batch[0]["start"])+len(mats))%3] if calibration else "carry"
        for t in range(0,horizon,20):
            _,_,f,_,v0,delta=model.step(t,policy,True)
            if not t:continue
            y=seq[:,:,20+t:40+t]
            c=pool(((y-v0)*delta).mean((1,2))[:,None])
            d=pool(delta.square().mean((1,2))[:,None])
            # Equal weight per source sequence up to physical RMS normalization.
            w=x.square().mean((1,2,3,4)).clamp_min(1e-8).rsqrt()[:,None,None,None]
            mats.append(torch.cat((f,c*w,d*w),1).permute(0,2,3,1).reshape(-1,10).cpu())
    return torch.cat(mats)


def calibrate(family,seed):
    start=time.perf_counter()
    model=ReliabilityPath(family,seed)
    data=Episodes("dipred","fit")
    rows=[r for r in data.cases(400,"fit",119) if r["re"] in model.reserved]
    obs=collect(model,data,rows,400,True).cuda()
    f,c,d=obs[:,:8],obs[:,8],obs[:,9]
    # The target is the squared-error benefit of a direction on held-out source
    # histories. The coefficient minimizes local risk; it is not a probability.
    norm=d.mean().clamp_min(1e-16)
    c,d=c/norm,d/norm
    result={}
    for kind,indices in COLS.items():
        z=f[:,indices]
        w=z.new_zeros(z.size(1),requires_grad=True)
        opt=torch.optim.LBFGS([w],lr=.6,max_iter=70,line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            a=torch.sigmoid(z@w)
            loss=(d*a.square()-2*c*a).mean()+.01*w.square().mean()
            loss.backward()
            return loss
        opt.step(closure)
        result[kind]=dict(w=w.detach().cpu(),features=indices)
    torch.save(dict(weights=result,calibration_files=sorted({r["file"] for r in rows}),
                    calibration_re=sorted(model.reserved),base_fit_files=sorted(model.trained),
                    score="conditional least-squares gain on keep-minus-reset output; deployed at state interpolation",
                    seconds=time.perf_counter()-start),weights_path(family,seed))
    print("calibrated",family,len(model.trained),len({r["file"] for r in rows}),round(time.perf_counter()-start,1),flush=True)


@torch.inference_mode()
def score(family,seed,horizon):
    model=ReliabilityPath(family,seed)
    model.coeff=torch.load(weights_path(family,seed),map_location="cuda")["weights"]
    data=Episodes("dipred","dev")
    rows=data.cases(horizon,"dev")
    for kind in KINDS:
        out=[]
        for batch in groups(rows,5):
            seq=data.load(batch,horizon)
            x=seq[:,:,:20].contiguous()
            model.begin(x,horizon)
            for t in range(0,horizon,20):
                v,p,f,g,v0,d=model.step(t,kind,diagnose=True)
                y=seq[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",kind,batch,t,v,y)
                area=g.mean((1,2,3)).tolist()
                change=(v-p).square().mean((1,2,3,4)).tolist()
                effect=torch.zeros_like(g) if d is None else pool((2*(y-v0)*d-d.square()).mean((1,2))[:,None])
                work=(np.zeros(len(batch)) if d is None else ((v-p)*(y-p)).mean((1,2,3,4)).cpu().numpy())
                for i,row in enumerate(out[-len(batch):]):
                    row.update(mean_carry=area[i],increment_energy=change[i],signed_work=float(work[i]),
                               carry_benefit=effect[i].mean().item())
                    if t and kind in COLS:
                        hi=g[i]>=g[i].median()
                        row.update(better_half_benefit=effect[i][hi].mean().item(),
                                   lower_half_benefit=effect[i][~hi].mean().item() if (~hi).any() else float('nan'))
        df=pd.DataFrame(out)
        df.to_csv(ROOT/"results/matched"/f"carry_reliability_dev_{horizon}_{family}_s{seed}_{kind}.csv.gz",index=False)
        print("reliability",family,kind,[float(df[(df.t>=a)&(df.t<b)].groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean()) for a,b in [(20,200),(0,200),(160,200),(0,horizon)]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["fit","score"])
    p.add_argument("--family",choices=["neural_transport","vortex_state"],default="vortex_state")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=400)
    a=p.parse_args()
    configure("cuda")
    if a.task=="fit":calibrate(a.family,a.seed)
    else:score(a.family,a.seed,a.horizon)
