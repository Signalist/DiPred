"""Estimate the remaining within-block velocity error along a single DiPred path."""
import argparse
import json
import math
import time

import pandas as pd
import torch

from .components import components
from .data import Episodes, ROOT, groups
from .lag_filter import FieldPath
from .metrics import record
from .posterior_rollout import Airfoil, checkpoint, inputs, spatial_basis
from .single_diffusion import SingleDiffusion, sample_seed
from wake_audit.evaluate import configure

MODES = ("ordered", "unordered", "final_only")
PRIMARY = json.loads((ROOT / "results/freeze_airfoil_posterior.json").read_text())["primary"]


def asset(mode, train_seed):
    return ROOT / "weights" / f"single_response_{mode}_{train_seed}.pt"


class Response:
    """A regional linear map between physical-time harmonics; no DC output."""
    def __init__(self):
        self.basis = spatial_basis().flatten(1)
        h = torch.arange(20, device="cuda") + .5
        k = torch.arange(1, 7, device="cuda")
        self.cos = math.sqrt(2.) * torch.cos(math.pi * k[:, None] * h / 20)

    def project(self, a, number):
        return torch.einsum("bctyx,kt->bcyxk", a - a.mean(2, keepdim=True), self.cos[:number]) / 20

    def features(self, h, b, p, intermediates, scale, mode):
        if mode == "final_only":
            # Parameter-matched alternative. Three deterministic views of final
            # output and input history replace the intermediate clean estimates.
            intermediates = [b-h, b-p, h-p]
        sources = [h, b, p, *intermediates]
        if mode == "unordered":
            sources = [v.sort(2).values for v in sources]
        features = torch.cat([self.project(v/scale, 4) for v in sources], -1)
        return features.permute(0,2,3,1,4).reshape(len(h),2048,-1)

    def target(self, y, p, scale):
        coef = self.project((y - p)/scale, 6)
        return coef.permute(0,2,3,1,4).reshape(len(y),2048,12)

    def increment(self, features, w, p, x, scale, action):
        coeff = torch.einsum("bsi,gs,gio->bso", features, self.basis, w)
        img = coeff.reshape(len(x),32,64,2,6).permute(0,3,4,1,2)
        delta = torch.einsum("bckyx,kt->bctyx", img, self.cos) * scale
        delta = delta - delta.mean(2,keepdim=True)
        axes = (2,3,4)
        prefix_ac = x - x.mean(2,keepdim=True)
        radius = prefix_ac.square().mean(axes,keepdim=True).sqrt()
        rms = delta.square().mean(axes,keepdim=True).clamp_min(1e-18).sqrt()
        delta = delta * (radius/rms).clamp(max=1)
        if action in ("direction","opposite","energy"):
            p_ac = p - p.mean(2,keepdim=True)
            power = p_ac.square().sum(axes, keepdim=True).clamp_min(1.e-16)
            delta = delta - p_ac * ((p_ac*delta).sum(axes, keepdim=True)/power)
            if action == "opposite":
                delta = -delta
            elif action == "energy":
                delta = p_ac * (torch.sqrt(1 + delta.square().sum(axes, keepdim=True)/power)-1)
        return delta


class Moments:
    def __init__(self, response):
        self.basis = response.basis.sqrt()
        self.xx = torch.zeros(3,8,48,48,dtype=torch.float64,device="cuda")
        self.xy = torch.zeros(3,8,48,12,dtype=torch.float64,device="cuda")

    def add(self, stage, f, y):
        # Local least squares with overlapping bilinear spatial weights.
        x = (self.basis[:, None, :, None]*f[None]).flatten(1,2)
        target = (self.basis[:, None, :, None]*y[None]).flatten(1,2)
        self.xx[stage] += x.transpose(1,2) @ x
        self.xy[stage] += x.transpose(1,2) @ target

    def solve(self):
        diag = self.xx.diagonal(dim1=-2,dim2=-1)
        ridge = .08 * diag + 1e-5 * diag.mean(-1,keepdim=True).clamp_min(1e-12)
        return torch.linalg.solve(self.xx + torch.diag_embed(ridge), self.xy).float()


def phase(t):
    return 0 if t < 80 else 1 if t < 200 else 2


class Path:
    def __init__(self):
        base = FieldPath("dipred")
        self.native = SingleDiffusion(base.system.base)
        self.strong = Airfoil(base, inputs(), PRIMARY)
        self.gains = torch.load(checkpoint(PRIMARY,42),map_location="cuda")["w"]
        self.response = Response()

    def begin(self, x, horizon, exclude=None):
        context = self.strong.base.system.bg.templates.context(x,exclude)
        self.strong.initialize(x, context, horizon)
        self.scale = x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-7)

    def issue(self, t, mode, weights=None, seeds=None, action="full", collect=()):
        h, x = self.strong.h, self.strong.x
        active = t >= 20 and mode in MODES and action != "off"
        needed = set(collect) if t >= 20 else set()
        if active:
            needed.add(mode)
        b, diffs = self.native.draw(h, seeds, capture=bool(needed - {"final_only"}))
        if mode == "native":
            self.strong.h = b.contiguous()
            return b, b, {}
        if mode == "flat":
            base = self.strong.base
            bg = base.system.center(x,h,b,self.strong.ref,t)
            p = b + base.flat(x,h,b,t,self.strong.ref,bg-b)
            self.strong.h = p.contiguous()
            return self.strong.h, b, {}
        p = self.strong.step(t,b,self.gains)[0]
        f = {name:self.response.features(h,b,p,diffs,self.scale,name) for name in needed}
        if active and weights is not None:
            delta = self.response.increment(f[mode],weights[phase(t)],p,x,self.scale,action)
            self.strong.h = (p+delta).contiguous()
        return self.strong.h, p, f


def seeds_for(rows, noise, time):
    if noise is None:
        return None
    return [sample_seed(noise,r["file"],r["start"],time) for r in rows]


@torch.inference_mode()
def fit(modes, train_seed, epochs, horizon):
    if horizon <= 200:
        raise ValueError("fitting all three stages requires more than 200 frames")
    started = time.perf_counter()
    path, data = Path(), Episodes("dipred","fit")
    weights = {}
    rows = data.cases(horizon,"fit",train_seed)
    # Fit the first pass on the common strong history. Later passes are on
    # each fitted policy's own publications; targets always use the current p.
    for epoch in range(epochs):
        stats = {m:Moments(path.response) for m in modes}
        for group in groups(rows,6):
            fields = data.load(group,horizon)
            x = fields[:,:,:20].contiguous()
            for mode in (("strong",) if epoch==0 else modes):
                path.begin(x,horizon,[r["group"] for r in group])
                to_fit = modes if epoch==0 else (mode,)
                for t in range(0,horizon,20):
                    _, p, f = path.issue(t,mode,weights.get(mode),collect=to_fit)
                    if t:
                        labels = path.response.target(fields[:,:,20+t:40+t],p,path.scale)
                        for target in to_fit:
                            stats[target].add(phase(t),f[target],labels)
        weights = {m:stats[m].solve() for m in modes}
        for m in modes:
            torch.save(dict(w=weights[m].cpu(),train_seed=train_seed,epoch=epoch+1,
                            source_files=[r["file"] for r in data.rows],train_horizon=horizon,
                            elapsed_joint_seconds=time.perf_counter()-started),asset(m,train_seed))
        print("completed fitting",epoch+1,modes,len(rows),round(time.perf_counter()-started,1),flush=True)


def score_path(mode, role, horizon, family_seed, noise, action):
    noise_tag = "zero" if noise is None else f"noise{noise}"
    return ROOT/"results/matched"/f"single_response_{role}_{horizon}_s{family_seed}_{noise_tag}_{mode}_{action}.csv.gz"


@torch.inference_mode()
def score(modes, role, horizon, family_seed, noise, action):
    path, data = Path(), Episodes("dipred",role)
    basis = torch.load(ROOT/"weights/gain_bank_dipred.pt",map_location="cuda")["basis"][:,:2].contiguous()
    rows = data.cases(horizon, role)
    for mode in modes:
        w = torch.load(asset(mode,family_seed),map_location="cuda")["w"] if mode in MODES else None
        output = []
        for batch in groups(rows,6):
            fields = data.load(batch,horizon)
            x = fields[:,:,:20].contiguous()
            path.begin(x,horizon)
            last_pred = last_truth = x[:,:,-1]
            for t in range(0,horizon,20):
                v,_,_ = path.issue(t,mode,w,seeds_for(batch,noise,t),action)
                y = fields[:,:,20+t:40+t]
                if not torch.isfinite(v).all():
                    raise ValueError((mode,t,"nonfinite prediction"))
                record(output,"single_diffusion",family_seed,role,mode,batch,t,v,y)
                for row, comp in zip(output[-len(batch):],components(x,y,v,basis,last_truth,last_pred)):
                    row.update(comp,noise=noise,action=action)
                last_pred, last_truth = v[:,:,-1], y[:,:,-1]
        dest = score_path(mode,role,horizon,family_seed,noise,action)
        df=pd.DataFrame(output)
        df.to_csv(dest,index=False)
        def avg(a):
            return a.groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean()
        print(role,mode,action,noise,[(span,float(avg(df[(df.t>=span[0])&(df.t<span[1])]))) for span in
                                     [(0,20),(20,200),(0,200),(160,200),(0,horizon)]],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["fit","score"])
    p.add_argument("--modes",nargs="+",default=list(MODES),choices=[*MODES,"native","flat","strong"])
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--train-seed",type=int,default=42)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--role",choices=["dev"],default="dev")
    p.add_argument("--noise",type=int)
    p.add_argument("--action",choices=["full","direction","opposite","energy","off"],default="full")
    a=p.parse_args()
    if a.horizon%20 or not 20<=a.horizon<=960:
        p.error("horizon must be a multiple of twenty between 20 and 960")
    configure("cuda")
    if a.task=="fit":
        if any(m not in MODES for m in a.modes):
            p.error("select trainable modes for fitting")
        fit(a.modes,a.train_seed,a.epochs,a.horizon)
    else:
        score(a.modes,a.role,a.horizon,a.train_seed,a.noise,a.action)
