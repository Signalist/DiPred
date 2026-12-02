"""Fit a post-first-window correction using evolving source spatial modes."""
import argparse
import time

import pandas as pd
import torch

from .components import components
from .contrast_modes import ContrastModes
from .data import Episodes, ROOT, groups
from .metrics import record
from .modal_covariance import ConditionalModes
from .propagation_clock import ClockMoments, hats, rate
from .posterior_rollout import RegionalMoments, spatial_basis
from .refinement_response import Path as Strong, seeds_for
from wake_audit.evaluate import configure
from .vorticity_defect import VorticityDefect

MODES = ("ordered","unordered","amplitude","within","mean_only","contrast","contrast_unordered","contrast_static","vortex","vortex_unordered","vortex_eulerian","vortex_reverse_flow","vortex_observed","vortex_observed_unordered","vortex_measured_mean")
CLOCKS = ("lead","convective","intrinsic")
CLOCK_MODES = tuple(f"{mode}_{clock}" for mode in MODES for clock in CLOCKS)
ACTIONS = ("full","reverse","drop_mean","drop_ac","no_current","direction","opposite","energy","frozen","early")


def asset(mode,seed):
    return ROOT/"weights"/f"airfoil_coherent_response_{mode}_s{seed}.pt"


class Corrector:
    def __init__(self):
        self.path = Strong()
        self.local_covariance = ConditionalModes()
        self.contrast = None
        self.vortex = VorticityDefect()
        self.grid = spatial_basis()

    def begin(self,x,horizon,mode,excluded=None):
        self.horizon = horizon
        strong = self.path.strong
        match = strong.base.system.bg.templates.context(x,excluded)
        strong.initialize(x,match,horizon)
        self.x = x
        self.clock = next((c for c in CLOCKS if mode.endswith("_"+c)), None)
        if self.clock:
            mode = mode[:-(len(self.clock)+1)]
            self.rate = rate(x,self.clock)
        self.mode = mode
        if mode.startswith("vortex"):
            self.modes = None
            self.vortex.begin(x,mode)
        elif mode.startswith("contrast"):
            if self.contrast is None:
                self.contrast = ContrastModes()
            self.modes = self.contrast
            self.modes.begin(x,strong.background,match,horizon,mode)
        else:
            self.modes = self.local_covariance
            self.modes.begin(x,strong.background,match,horizon,mode)

    def step(self,t,weights,noise=None,action="full"):
        strong = self.path.strong
        h = strong.h
        b,_ = self.path.native.draw(h,noise,capture=False)
        p = strong.step(t,b,self.path.gains)[0]
        if t==0:
            return p,p,None
        f = self.vortex.fields(h,p,self.mode) if self.mode.startswith("vortex") else self.modes.fields(p,t)
        if action == "frozen":
            f[0],_,f[2] = self.modes.fields(p,20)
        if self.mode == "amplitude":
            # Same gains, same observed inputs and source subspace. Only a
            # signed, temporally ordered transported source field is removed.
            carrier = -f[1]
            axes = (2,3,4)
            unit = carrier / carrier.square().mean(axes,keepdim=True).clamp_min(1e-16).sqrt()
            f[0] = unit * f[0].square().mean(axes,keepdim=True).sqrt()
            f[2] = unit * f[2].square().mean(axes,keepdim=True).sqrt()
        if self.mode=="contrast_static":
            f[0] = torch.zeros_like(f[0])
        if self.mode=="within" or action=="drop_mean":
            f[2] = torch.zeros_like(f[2])
        if self.mode=="mean_only" or action=="drop_ac":
            f[0] = torch.zeros_like(f[0])
            f[1] = torch.zeros_like(f[1])
        if action=="no_current":
            f[1] = torch.zeros_like(f[1])
        if action=="reverse":
            f[0],f[2] = -f[0],-f[2]
        if weights is None:
            return p,p,f
        if self.clock:
            coef = torch.einsum("ba,acik->bcik",hats(self.rate,t),weights)
            g = torch.einsum("bcik,kyx->bciyx",coef,self.grid)
        else:
            g = torch.einsum("cik,kyx->ciyx",weights[1+(t>=80)+(t>=200)],self.grid)[None]
        delta = sum(g[:,:,i,None]*v for i,v in enumerate(f))
        if action in ("direction","opposite","energy"):
            # Equal mean and AC energy for +/- at common p. Preserve the
            # common block-mean prediction in both, and isolate velocity direction.
            dc = delta.mean(2,keepdim=True)
            axes = (2,3,4)
            a = p - p.mean(2,keepdim=True)
            norm = a.square().sum(axes,keepdim=True).clamp_min(1e-16)
            change = delta-dc
            u = change - a*(change*a).sum(axes,keepdim=True)/norm
            if action=="energy":
                delta = dc+a*(torch.sqrt(1+u.square().sum(axes,keepdim=True)/norm)-1)
            else:
                delta = dc+(u if action=="direction" else -u)
        if action=="early" and t>=40:
            delta = torch.zeros_like(delta)
        v = (p+delta).contiguous()
        strong.h = v
        return v,p,f


@torch.inference_mode()
def fit(modes,seed,horizon,epochs):
    start = time.perf_counter()
    model,data = Corrector(),Episodes("dipred","fit")
    w = {}
    rows = data.cases(horizon,"fit",seed)
    for epoch in range(epochs):
        eq = RegionalMoments(len(modes),model.grid)
        clocks = {m:ClockMoments(model.grid) for m in modes if m in CLOCK_MODES}
        for batch in groups(rows,6):
            seq = data.load(batch,horizon)
            x = seq[:,:,:20].contiguous()
            inv = x.square().mean((1,2,3,4),keepdim=True).clamp_min(1e-10).reciprocal()
            for i,m in enumerate(modes):
                model.begin(x,horizon,m,[r["group"] for r in batch])
                for t in range(0,horizon,20):
                    _,p,f = model.step(t,w.get(m))
                    if t:
                        target = seq[:,:,20+t:40+t]-p
                        if model.clock:
                            clocks[m].add(hats(model.rate,t),f,target,inv)
                        else:
                            eq.add(i,1+(t>=80)+(t>=200),f,target,inv)
        params = eq.solve()
        for i,m in enumerate(modes):
            w[m]=clocks[m].solve() if m in clocks else params[i]
            torch.save(dict(w=w[m].cpu(),seed=seed,epoch=epoch+1,source_files=[r["file"] for r in data.rows],
                            horizon=horizon,elapsed_joint_seconds=time.perf_counter()-start),asset(m,seed))
        print("modal response fit",epoch+1,modes,len(rows),round(time.perf_counter()-start,1),flush=True)


def destination(role,horizon,seed,noise,m,action):
    return ROOT/"results/matched"/f"coherent_response_{role}_{horizon}_s{seed}_{'zero' if noise is None else 'noise'+str(noise)}_{m}_{action}.csv.gz"


@torch.inference_mode()
def score(modes,role,horizon,seed,noise,actions):
    model,data = Corrector(),Episodes("dipred",role)
    basis = torch.load(ROOT/"weights/gain_bank_dipred.pt",map_location="cuda")["basis"][:,:2].contiguous()
    rows = data.cases(horizon,role)
    for m in modes:
        w = torch.load(asset(m,seed),map_location="cuda")["w"]
        for action in actions:
            out = []
            for batch in groups(rows,6):
                seq = data.load(batch,horizon)
                x = seq[:,:,:20].contiguous()
                model.begin(x,horizon,m)
                last_v = last_y = x[:,:,-1]
                for t in range(0,horizon,20):
                    v,p,_=model.step(t,w,seeds_for(batch,noise,t),action)
                    y=seq[:,:,20+t:40+t]
                    if not torch.isfinite(v).all():
                        raise FloatingPointError((m,t))
                    record(out,"single_diffusion",seed,role,m,batch,t,v,y)
                    before=(p-y).square().mean((1,2,3,4))
                    cross=((y-p)*(v-p)).mean((1,2,3,4))
                    energy=(v-p).square().mean((1,2,3,4))
                    for row,comp,(old,inner,cost) in zip(out[-len(batch):],components(x,y,v,basis,last_y,last_v),
                                                      torch.stack((before,cross,energy),1).tolist()):
                        row.update(comp,old_on_current=old,signed_work=inner,increment_energy=cost,noise=noise,action=action)
                    last_v,last_y=v[:,:,-1],y[:,:,-1]
            df=pd.DataFrame(out)
            df.to_csv(destination(role,horizon,seed,noise,m,action),index=False)
            def avg(a):
                return a.groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean()
            print(role,m,action,noise,[(span,float(avg(df[(df.t>=span[0])&(df.t<span[1])]))) for span in
                                      [(20,200),(0,200),(160,200),(0,horizon)]],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["fit","score"])
    parser.add_argument("--modes",choices=(*MODES,*CLOCK_MODES),nargs="+",default=["ordered","unordered"])
    parser.add_argument("--actions",choices=ACTIONS,nargs="+",default=["full"])
    parser.add_argument("--horizon",type=int,default=400)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--noise",type=int)
    args=parser.parse_args()
    configure("cuda")
    if args.horizon%20 or not 20<=args.horizon<=960:
        parser.error("horizon must be a multiple of 20 through 960")
    if args.task=="fit":
        fit(args.modes,args.seed,args.horizon,args.epochs)
    else:
        score(args.modes,"dev",args.horizon,args.seed,args.noise,args.actions)
