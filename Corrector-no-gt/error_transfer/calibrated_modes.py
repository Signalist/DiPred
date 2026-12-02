"""Learn the signed gain of two independently constructed modal error directions."""
import argparse
import time

import pandas as pd
import torch

from .modal_covariance import ConditionalModes
from .data import Episodes, ROOT, groups
from .metrics import record
from .prefix_skill import measurements
from .refinement_response import Path as Strong, seeds_for
from wake_audit.evaluate import configure

CALIBRATIONS=("fixed","lead","magnitude","speed_lead","simple","conditional")
CONTROL=("ordered","unordered","ordered_prior")
ACTIONS=("full","direction","opposite","energy","uncoupled","static","early","remove_mean")


def file(mode,cal,seed):
    return ROOT/"weights"/f"airfoil_signed_gain_{mode}_{cal}_s{seed}.pt"


class SignedGain:
    def __init__(self):
        self.path=Strong()
        self.modes=ConditionalModes()
        self.bank=self.modes.bank

    def begin(self,x,horizon,mode,excluded=None):
        self.mode=mode
        strong=self.path.strong
        match=strong.base.system.bg.templates.context(x,excluded)
        strong.initialize(x,match,horizon)
        self.modes.begin(x,strong.background,match,horizon,"ordered" if mode=="ordered_prior" else mode)
        self.x=x
        self.speed=x.square().sum(1).mean((1,2,3)).sqrt()
        self.ac=(x-x.mean(2,keepdim=True)).square().mean((2,3,4)).clamp_min(1e-12).sqrt()
        self.excluded=excluded
        self.skill=None

    def predict(self,t,noise,action):
        strong=self.path.strong
        h=strong.h
        b,_=self.path.native.draw(h,noise)
        p=strong.step(t,b,self.path.gains)[0]
        if t==0:
            return p,None
        # The source-mode forecast and the forecast's current mode projection
        # define a residual relative to this actual history and diffusion draw.
        f=self.modes.fields(p,t)
        # For ConditionalModes, f[0] is transported AC, f[1] minus the current
        # AC in the same subspace, f[2] the transported block's physical mean.
        candidate=f[0]+(0 if action=="uncoupled" or self.mode=="ordered_prior" else f[1])
        if self.mode=="ordered_prior":
            pac=self.x-self.x.mean(2,keepdim=True)
        else:
            pac=p-p.mean(2,keepdim=True)
        inner=(candidate*pac).sum((2,3,4),keepdim=True)
        denom=pac.square().sum((2,3,4),keepdim=True).clamp_min(1e-14)
        wave=candidate-pac*(inner/denom)
        return p,(f[2],wave)

    def regressors(self,t,fields,cal):
        shape=fields[0].shape[:2]
        ones=self.x.new_ones(shape)
        age=ones*(t/(80+t))
        speed=(self.speed/.20).log().clamp(-2,2)[:,None].expand_as(ones)
        plain=[ones]
        if cal in ("lead","speed_lead","simple","conditional"):
            plain.append(age)
        if cal in ("speed_lead","simple","conditional"):
            plain.extend([speed,speed*age])
        a=torch.stack(plain,-1)[:,:,None].expand(-1,-1,2,-1)
        if cal in ("magnitude","simple","conditional"):
            size=torch.stack([v.square().mean((2,3,4)).clamp_min(1e-16).sqrt()/self.ac for v in fields],2)
            size=(size+.02).log().clamp(-4,2)/2
            a=torch.cat((a,size[:,:,:,None]),-1)
        if cal=="conditional":
            if self.skill is None:
                self.skill=measurements(self.x,self.path.strong.base.system.bg.templates,self.bank,self.excluded)
            q=self.skill[:,:,None,None].expand(-1,-1,2,-1)
            a=torch.cat((a,q,q*age[:,:,None,None]),-1)
        return a

    def release(self,t,p,fields,cal,weights,action,observe_gain=None):
        if t==0 or (action=="early" and t>=40):
            if observe_gain is not None:
                observe_gain(t,p,p,p.new_zeros(len(p),2,2))
            return p
        feats=self.regressors(t,fields,cal)
        mult=torch.einsum('bcfi,cfi->bcf',feats,weights).clamp(-1.5,1.5)
        dc=mult[:,:,0,None,None,None]*fields[0]
        wave=mult[:,:,1,None,None,None]*fields[1]
        if action=="static":
            wave=0
        elif action=="remove_mean":
            dc=0
        elif action=="opposite":
            wave=-wave
        elif action=="energy":
            pac=p-p.mean(2,keepdim=True)
            norm=pac.square().sum((2,3,4),keepdim=True).clamp_min(1e-14)
            wave=pac*((1+wave.square().sum((2,3,4),keepdim=True)/norm).sqrt()-1)
        v=(p+dc+wave).contiguous()
        self.path.strong.h=v
        if observe_gain is not None:
            observe_gain(t,p,v,mult)
        return v


class LeastSquares:
    def __init__(self,n):
        self.xx=torch.zeros(2,2,n,n,device='cuda',dtype=torch.float64)
        self.xy=torch.zeros(2,2,n,device='cuda',dtype=torch.float64)

    def add(self,z,fields,e,weight):
        cov=torch.stack([(f*e).mean((2,3,4)) for f in fields],-1)
        power=torch.stack([f.square().mean((2,3,4)) for f in fields],-1)
        z=z.double()
        self.xx+=torch.einsum('bcfi,bcfj,bcf->cfij',z,z,(weight*power).double())
        self.xy+=torch.einsum('bcfi,bcf->cfi',z,(weight*cov).double())

    def solve(self):
        diag=self.xx.diagonal(dim1=-2,dim2=-1)
        ridge=.035*diag+.002*diag.mean(-1,keepdim=True)+1e-13
        return torch.linalg.solve(self.xx+torch.diag_embed(ridge),self.xy.unsqueeze(-1)).squeeze(-1).float()


@torch.inference_mode()
def fit(modes,calibrations,seed,epochs,horizon):
    start=time.perf_counter()
    model,data=SignedGain(),Episodes("dipred","fit")
    rows=data.cases(horizon,"fit",seed)
    w={}
    for epoch in range(epochs):
        stats={}
        for batch in groups(rows,6):
            seq=data.load(batch,horizon)
            x=seq[:,:,:20].contiguous()
            # Source files receive equal counts; a mild speed normalization
            # gives the high-amplitude regimes more weight than relative MSE.
            weight=x.square().mean((1,2,3,4)).clamp_min(1e-8).rsqrt()[:,None,None]
            for m in modes:
                for policy in (["strong"] if epoch==0 else calibrations):
                    model.begin(x,horizon,m,[r["group"] for r in batch])
                    for t in range(0,horizon,20):
                        p,fields=model.predict(t,None,"full")
                        if t==0:
                            continue
                        y=seq[:,:,20+t:40+t]
                        if policy!="strong":
                            model.release(t,p,fields,policy,w[(m,policy)],"full")
                        for c in (calibrations if policy=="strong" else [policy]):
                            z=model.regressors(t,fields,c)
                            if (m,c) not in stats:
                                stats[(m,c)]=LeastSquares(z.size(-1))
                            stats[(m,c)].add(z,fields,y-p,weight)
        w={key:eq.solve() for key,eq in stats.items()}
        for (m,c),v in w.items():
            torch.save(dict(w=v.cpu(),train_seed=seed,epoch=epoch+1,source_files=[r["file"] for r in data.rows],
                            seconds=time.perf_counter()-start,horizon=horizon),file(m,c,seed))
        print("calibrated mode",epoch+1,modes,calibrations,round(time.perf_counter()-start,1),flush=True)


def dest(role,horizon,seed,noise,m,c,action):
    label='zero' if noise is None else str(noise)
    return ROOT/"results/matched"/f"signed_gain_{role}_{horizon}_s{seed}_{label}_{m}_{c}_{action}.csv.gz"


@torch.inference_mode()
def score(modes,calibrations,seed,horizon,noise,actions):
    model,data=SignedGain(),Episodes("dipred","dev")
    rows=data.cases(horizon,"dev")
    for m in modes:
        for c in calibrations:
            w=torch.load(file(m,c,seed),map_location="cuda")["w"]
            for action in actions:
                out=[]
                for batch in groups(rows,6):
                    seq=data.load(batch,horizon)
                    x=seq[:,:,:20].contiguous()
                    model.begin(x,horizon,m)
                    for t in range(0,horizon,20):
                        p,f=model.predict(t,seeds_for(batch,noise,t),action)
                        v=model.release(t,p,f,c,w,action)
                        y=seq[:,:,20+t:40+t]
                        if not torch.isfinite(v).all():raise FloatingPointError((c,t))
                        record(out,"single_diffusion",seed,"dev",m,batch,t,v,y)
                        stats=torch.stack(((p-y).square().mean((1,2,3,4)),((v-p)*(y-p)).mean((1,2,3,4)),
                                           (v-p).square().mean((1,2,3,4))),1).tolist()
                        quality_values=model.skill.tolist() if model.skill is not None else [[None,None]]*len(batch)
                        for row,values,quality in zip(out[-len(batch):],stats,quality_values):
                            row.update(calibration=c,old_on_current=values[0],signed_work=values[1],increment_energy=values[2],
                                       prefix_skill_u=quality[0],prefix_skill_v=quality[1],action=action)
                df=pd.DataFrame(out)
                df.to_csv(dest("dev",horizon,seed,noise,m,c,action),index=False)
                def avg(a):return a.groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean()
                print("dev",m,c,action,noise,[float(avg(df[(df.t>=a)&(df.t<b)])) for a,b in [(20,200),(0,200),(160,200),(0,horizon)]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["fit","score"])
    p.add_argument("--modes",choices=CONTROL,nargs="+",default=["ordered","unordered"])
    p.add_argument("--calibrations",choices=CALIBRATIONS,nargs="+",default=list(CALIBRATIONS))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=400)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--noise",type=int)
    p.add_argument("--actions",choices=ACTIONS,nargs="+",default=["full"])
    args=p.parse_args()
    configure("cuda")
    if args.task=="fit":fit(args.modes,args.calibrations,args.seed,args.epochs,args.horizon)
    else:score(args.modes,args.calibrations,args.seed,args.horizon,args.noise,args.actions)
