"""Teach a single draw its signed current and propagated response to its known noise.

Two offline forks share an issued history. Only the parent-window noise differs.
The next window shares its noise again, isolating propagation through feedback.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .decoder_error_state import perpendicular
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure

MODES = ("joint","diagonal","unordered")
POLICIES = ("base","joint","carry","diagonal","unordered","reverse_prior","energy","amplitude")


def asset(seed):
    return ROOT/"weights"/f"sampled_error_response_s{seed}.pt"


def centered(z):
    return z-z.mean(2,keepdim=True)


def issue(model,t,seeds):
    net=model.gain.path.native.native.net.net
    inputs=[]
    calls=0
    def observe(module,args):
        nonlocal calls
        if calls%4==0:
            inputs.append(args[0])
        calls+=1
    hook=net.register_forward_pre_hook(observe)
    try:
        p,f=model.gain.predict(t,seeds,"full")
    finally:
        hook.remove()
    if calls!=4*(1 if seeds is None else len(p)):
        raise RuntimeError("unexpected denoiser evaluations")
    p=model.gain.release(t,p,f,"speed_lead",model.w,"full")
    return p,torch.cat(inputs)


def shuffle(noise,rows,t):
    moved=[]
    for i,r in enumerate(rows):
        gen=torch.Generator().manual_seed(sample_seed(194982,r["file"],r["start"],t))
        perm=torch.randperm(20,generator=gen).to(noise.device)
        moved.append(noise[i].index_select(1,perm))
    return torch.stack(moved)


def response(kernel,noise,base):
    flat=F.conv2d(noise.flatten(1,2),kernel,padding=1)
    signal=centered(flat.reshape_as(base))
    return perpendicular(signal,centered(base))


def with_energy(direction,reference):
    energy=lambda a:a.square().sum((2,3,4),keepdim=True)
    return direction*(energy(reference)/energy(direction).clamp_min(1.e-24)).sqrt()


class Moments:
    def __init__(self):
        self.by_file={}

    def add(self,rows,noise,target,t):
        n=F.unfold(noise.flatten(1,2),3,padding=1).transpose(1,2)
        y=target.flatten(1,2).flatten(2).transpose(1,2)
        for i,r in enumerate(rows):
            phase=sample_seed(531,r["file"],r["start"],t)%4
            a=torch.cat((n[i,phase::4],y[i,phase::4]),1).double()
            sample=a.T@a
            name=(r["re"],r["file"])
            self.by_file[name]=self.by_file.get(name,0)+sample

    def fit(self,training,diagonal):
        stats={}
        for (regime,file),m in self.by_file.items():
            if file in training:
                stats.setdefault(regime,[]).append(m)
        g=sum(torch.stack(v).mean(0) for v in stats.values())
        xx,xy=g[:360,:360],g[:360,360:]
        def solve(xx,xy):
            return torch.linalg.solve(xx+.04*torch.diag(xx.diag().clamp_min(1.e-15)),xy)
        if diagonal:
            coef=torch.zeros_like(xy)
            for j in range(20):
                channels=torch.tensor((j,20+j),device=g.device)
                ix=(channels[:,None]*9+torch.arange(9,device=g.device)).flatten()
                coef[ix[:,None],channels]=solve(xx[ix[:,None],ix],xy[ix[:,None],channels])
        else:
            coef=solve(xx,xy)
        return coef.T.reshape(40,40,3,3).float().contiguous()

    def diagnostics(self,coef,held):
        w=coef.flatten(1).T.double()
        rows=[]
        for (regime,file),m in self.by_file.items():
            yy=float(m[360:,360:].trace())
            align=float((w*m[:360,360:]).sum())
            power=float((w*(m[:360,:360]@w)).sum())
            rows.append(dict(file=file,condition=regime,held=file in held,target=yy,
                             align=align,energy=power,explained=(2*align-power)/max(yy,1.e-30)))
        return rows


@torch.inference_mode()
def train(seed):
    tic=time.perf_counter()
    model=Observer()
    ds=Episodes("dipred","fit")
    rows=ds.cases(100,"fit",seed)
    # Two distinct prefixes per file. Fitting and testing membership uses files.
    rows=[r for file in sorted({r["file"] for r in rows})
          for r in [v for v in rows if v["file"]==file][::2]]
    held_re=set(sorted({r["re"] for r in rows})[1::3])
    held={r["file"] for r in rows if r["re"] in held_re}
    training={r["file"] for r in rows}-held
    kernels={}
    results=[]
    for stage in ("parent","child"):
        banks={m:Moments() for m in ("joint","unordered")}
        for batch in groups(rows,4):
            x=ds.load(batch,100)[:,:,:20].contiguous()
            model.gain.begin(x,100,"ordered",[r["group"] for r in batch])
            issue(model,0,seeds_for(batch,73011+seed,0))
            for t in (20,60):
                start_h=model.gain.path.strong.h
                members=[]
                for member in (0,1):
                    model.gain.path.strong.h=start_h
                    p,noise=issue(model,t,seeds_for(batch,19181+seed+member*727,t))
                    if stage=="child":
                        model.gain.path.strong.h=(p+response(kernels["parent_joint"],noise,p)).contiguous()
                        # Identical child noise. Any remaining difference is
                        # caused by the already corrected parent release.
                        cp,cn=issue(model,t+20,seeds_for(batch,97011+seed,t+20))
                        p=cp+response(kernels["parent_joint"],cn,cp)
                    members.append((p,noise))
                a,na=members[0]
                b,nb=members[1]
                noise=na-nb
                target=centered(b-a)
                for mode,source in (("joint",noise),("unordered",shuffle(noise,batch,t))):
                    banks[mode].add(batch,source,target,t)
                if t==20:
                    # Both stages use the same independent reference history at
                    # the next fork. Neither training pair enters that history.
                    model.gain.path.strong.h=start_h
                    issue(model,t,seeds_for(batch,73011+seed,t))
                    issue(model,t+20,seeds_for(batch,73011+seed,t+20))
        for mode in MODES:
            bank=banks["unordered" if mode=="unordered" else "joint"]
            k=bank.fit(training,mode=="diagonal")
            kernels[stage+"_"+mode]=k
            results.extend(dict(stage=stage,mode=mode,**r) for r in bank.diagnostics(k,held))
        print("paired fork",seed,stage,len(rows),round(time.perf_counter()-tic,1),flush=True)
    torch.save(dict(kernels={k:v.cpu() for k,v in kernels.items()},seed=seed,fit_files=sorted(training),
                    held_files=sorted(held),paired_parent_leads=[20,60],equal_child_noise=True,
                    normalization="temporal mean removed in fit, projected orthogonally to issued AC at deployment"),
               asset(seed))
    df=pd.DataFrame(results)
    df.to_csv(ROOT/"results"/f"sampled_error_response_s{seed}.csv.gz",index=False)
    print(df[df.held].groupby(["stage","mode","condition"]).explained.mean().groupby(["stage","mode"]).mean(),flush=True)


class SampledResponse:
    def __init__(self,seed,policy):
        self.base=Observer()
        self.k=torch.load(asset(seed),map_location="cuda")["kernels"]
        self.policy=policy

    def begin(self,x,horizon,exclude=None):
        self.base.gain.begin(x,horizon,"ordered",exclude)
        self.prior=None

    def step(self,t,rows,noise_seed):
        p,noise=issue(self.base,t,seeds_for(rows,noise_seed,t))
        previous,self.prior=self.prior,noise
        if not t or self.policy=="base":
            return p,p,p
        mode=self.policy if self.policy in ("diagonal","unordered") else "joint"
        z=shuffle(noise,rows,t) if mode=="unordered" else noise
        immediate=response(self.k["parent_"+mode],z,p)
        extra=torch.zeros_like(immediate)
        if t>=40 and self.policy in ("carry","reverse_prior","energy"):
            prev=previous.flip(2) if self.policy=="reverse_prior" else previous
            extra=response(self.k["child_joint"],prev,p)
        d=immediate+extra
        if self.policy=="energy":
            d=with_energy(immediate,d)
        elif self.policy=="amplitude":
            # A contraction of the current physical fluctuations with the same
            # energy as the fully directional current-window update.
            d=with_energy(-centered(p),immediate)
        v=(p+d).contiguous()
        self.base.gain.path.strong.h=v
        return v,p,p+immediate


@torch.inference_mode()
def evaluate(seed,policies,horizon,noise):
    ds=Episodes("dipred","dev")
    cases=ds.cases(horizon,"dev")
    for policy in policies:
        model=SampledResponse(seed,policy)
        out=[]
        for batch in groups(cases,4):
            s=ds.load(batch,horizon)
            model.begin(s[:,:,:20].contiguous(),horizon)
            for t in range(0,horizon,20):
                v,p,q=model.step(t,batch,noise)
                y=s[:,:,20+t:40+t]
                if not v.isfinite().all():
                    raise RuntimeError((seed,t,policy))
                record(out,"single_diffusion",seed,"dev",policy,batch,t,v,y)
                d=v-p
                extra=v-q
                cols=torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),d.square().mean((1,2,3,4)),
                                  (2*extra*(y-q)-extra.square()).mean((1,2,3,4)),
                                  d.mean(2).abs().amax((1,2,3))),1).cpu().tolist()
                for row,stat in zip(out[-len(batch):],cols):
                    row.update(zip(("direct","energy","extra_direct","max_time_mean"),stat))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        path=ROOT/"results/matched"/f"decoder_forecast_fork_dev_{horizon}_s{seed}_{tag}_{policy}.csv.gz"
        df.to_csv(path,index=False)
        a=df[df.t>=20].groupby(["condition","file"])[["mse","direct","extra_direct"]].mean().groupby("condition").mean().mean()
        print("fork rollout",seed,policy,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("fit","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--policies",nargs="+",choices=POLICIES,default=list(POLICIES))
    ap.add_argument("--horizon",type=int,default=200)
    ap.add_argument("--noise-seed",type=int)
    args=ap.parse_args()
    configure("cuda")
    if args.task=="fit":
        train(args.seed)
    else:
        evaluate(args.seed,args.policies,args.horizon,args.noise_seed)
