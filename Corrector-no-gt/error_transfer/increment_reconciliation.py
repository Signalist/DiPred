"""Reconcile physical-frame innovations of a single issued DiPred forecast."""
import argparse

import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from .residual_sign_state import issue
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure


FIT_MODES=("carry","reset","white","unordered","within")
INTERVENTIONS=("clear","reverse","first")
LAGS=3


def asset(mode,seed):
    return ROOT/"weights"/f"increment_reconciliation_{mode}_s{seed}.pt"


def parts(v):
    n,c,t,ny,nx=v.shape
    return v.reshape(n,c,t,ny,4,nx//4).permute(0,1,4,2,3,5).flatten(-2)


def field(v):
    n,c,g,t,pixels=v.shape
    return v.reshape(n,c,g,t,32,16).permute(0,1,3,4,2,5).reshape(n,c,t,32,64)


def law(x,rows,mode):
    if mode=="unordered":
        permutations=[torch.randperm(20,generator=torch.Generator().manual_seed(
            sample_seed(14891,r["file"],r["start"],0))) for r in rows]
        order=torch.stack(permutations).to(x.device)
        x=x.gather(2,order[:,None,:,None,None].expand_as(x))
    z=parts(x).double().diff(dim=-2)
    past=torch.stack([z[...,LAGS-k:-k,:] for k in range(1,LAGS+1)],-3).flatten(-2)
    target=z[...,LAGS:,:].flatten(-2).unsqueeze(-1)
    gram=past@past.transpose(-1,-2)
    ridge=.15*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-9)
    eye=torch.eye(LAGS,device=x.device,dtype=z.dtype)
    a=torch.linalg.solve(gram+ridge[...,None,None]*eye,past@target).squeeze(-1)
    if mode=="white":
        a=torch.zeros_like(a)
    # For u, an AR(3) on consecutive increments is a 5-tap innovation.
    q=torch.cat((torch.ones_like(a[...,:1]),-a),-1)
    q=torch.nn.functional.pad(q,(0,1))-torch.nn.functional.pad(q,(1,0))
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-20)
    lag=torch.arange(20,device=x.device)[:,None]-torch.arange(-4,20,device=x.device)[None]
    op=q[...,lag.clamp(0,4)]*((lag>=0)&(lag<=4))
    if mode=="within":
        op[...,:4,:]=0.
    left,cur=op[...,:4],op[...,4:]
    adj=cur.transpose(-1,-2)
    # Unit data fidelity and unit normalized innovation precision.
    gain=torch.linalg.solve(torch.eye(20,device=x.device,dtype=z.dtype)+adj@cur,adj)
    return left.float(),cur.float(),gain.float()


def tangent(v,p):
    p=p-p.mean(-2,keepdim=True)
    v=v-v.mean(-2,keepdim=True)
    return v-p*((v*p).sum(-2,keepdim=True)/p.square().sum(-2,keepdim=True).clamp_min(1e-20))


def constant_power(delta,p):
    ac=p-p.mean(-2,keepdim=True)
    size=ac.square().sum(-2,keepdim=True)
    scale=(size/(ac+delta).square().sum(-2,keepdim=True).clamp_min(1e-25)).sqrt()
    return torch.where(size>1e-20,(ac+delta)*scale-ac,torch.zeros_like(ac))


class Reconciler:
    def __init__(self,mode):
        self.mode=mode
        self.base=Observer()

    def begin(self,x,horizon,rows,exclude):
        self.base.gain.begin(x,horizon,"ordered",exclude)
        self.left,self.cur,self.gain=law(x,rows,self.mode)
        self.last_p=self.last_c=self.message=self.first=None

    def step(self,t,rows,w,noise=None):
        p=issue(self.base,t,seeds_for(rows,noise,t))
        if self.mode=="base":
            return p,p,None
        strong=parts(p)
        correction=parts(p-self.base.gain.path.native.field)
        past_p,past_c=self.last_p,self.last_c
        self.last_p=strong[...,-4:,:].contiguous()
        self.last_c=correction[...,-4:,:].contiguous()
        if not t:
            self.message=torch.zeros_like(self.last_p)
            return p,p,None
        # Subtract a site-specific constant for numerical conditioning.
        level=strong.mean(-2,keepdim=True)
        c0=correction.mean(-2,keepdim=True)
        dp=self.cur@(strong-level)+self.left@(past_p-level)
        dc=self.cur@(correction-c0)+self.left@(past_c-c0)
        f=tangent(-(self.gain@dp),strong)
        g=tangent(self.gain@dc,strong)
        msg=self.message
        if self.mode in ("reset","clear","within"):
            msg=torch.zeros_like(msg)
        elif self.mode=="reverse":
            msg=msg.flip(-2)
        elif self.mode=="first" and self.first is not None:
            msg=self.first
        parent=tangent(-(self.gain@(self.left@msg)),strong)
        if w is None:
            return p,p,(f,g,parent)
        delta=w[...,0,None,None]*f+w[...,1,None,None]*g+parent
        v=(p+field(constant_power(delta,strong))).contiguous()
        self.base.gain.path.strong.h=v
        self.message=parts(v-p)[...,-4:,:].contiguous()
        if self.first is None:
            self.first=self.message
        return v,p,(f,g,parent)


def solve(moments):
    gram,cross=moments
    ridge=.15*gram.diagonal(dim1=-2,dim2=-1)+1e-16
    return torch.linalg.solve(gram+torch.diag_embed(ridge),cross.unsqueeze(-1)).squeeze(-1).float()


@torch.inference_mode()
def collect(ds,rows,mode,w):
    counts=pd.Series([r["re"] for r in rows]).value_counts()
    gram=torch.zeros(2,4,2,2,device="cuda",dtype=torch.float64)
    cross=torch.zeros_like(gram[...,0])
    model=Reconciler(mode)
    for batch in groups(rows,5):
        s=ds.load(batch,200)
        model.begin(s[:,:,:20].contiguous(),200,batch,[r["group"] for r in batch])
        mass=gram.new_tensor([1/counts[r["re"]] for r in batch])[:,None,None,None]
        for t in range(0,200,20):
            v,p,f=model.step(t,batch,w)
            if not t:
                continue
            a,b,parent=f
            z=torch.stack((a,b),-3).flatten(-2).double()
            target=(parts(s[:,:,20+t:40+t]-p)-parent).flatten(-2).double()
            # The field targets are measured on this policy's freshly issued history.
            gram+=((z@z.transpose(-1,-2))*mass.unsqueeze(-1)).sum(0)
            cross+=((z@target.unsqueeze(-1)).squeeze(-1)*mass).sum(0)
    return solve((gram,cross))


@torch.inference_mode()
def fit(seed,modes):
    ds=Episodes("dipred","fit")
    cases=ds.cases(200,"fit",seed)
    held=set(sorted({r["re"] for r in cases})[1::3])
    train=[r for r in cases if r["re"] not in held]
    for mode in modes:
        w=collect(ds,train,mode,None)
        w=collect(ds,train,mode,w)
        assert w.isfinite().all()
        torch.save(dict(w=w.cpu(),seed=seed,mode=mode,fit_files=sorted({r["file"] for r in train}),
                        reserved_files=sorted({r["file"] for r in cases if r["re"] in held})),asset(mode,seed))
        print("fitted",seed,mode,w.abs().amax().item(),flush=True)


@torch.inference_mode()
def score(seed,role,arms,horizon,noise):
    ds=Episodes("dipred","fit" if role=="source" else "dev")
    rows=ds.cases(horizon,"fit" if role=="source" else "dev",seed)
    if role=="source":
        reserved=set(torch.load(asset("carry",seed),map_location="cpu")["reserved_files"])
        rows=[r for r in rows if r["file"] in reserved]
    for arm in arms:
        ck="carry" if arm in (*INTERVENTIONS,"base") else arm
        w=torch.load(asset(ck,seed),map_location="cuda")["w"]
        m=Reconciler(arm)
        out=[]
        for batch in groups(rows,4):
            s=ds.load(batch,horizon)
            m.begin(s[:,:,:20].contiguous(),horizon,batch,[r["group"] for r in batch] if role=="source" else None)
            for t in range(0,horizon,20):
                v,p,signals=m.step(t,batch,w,noise)
                y=s[:,:,20+t:40+t]
                if not v.isfinite().all():
                    raise ValueError((arm,seed,t))
                record(out,"single_diffusion",seed,role,arm,batch,t,v,y)
                d=v-p
                total=(2*d*(y-p)-d.square()).mean((1,2,3,4))
                mean=d.mean(2).abs().amax((1,2,3))
                power=((v-v.mean(2,keepdim=True)).square().mean(2)-
                       (p-p.mean(2,keepdim=True)).square().mean(2)).abs().amax((1,2,3))
                memory_mse=torch.zeros_like(total)
                memory_power=torch.zeros_like(total)
                if signals is not None and t:
                    f,g,parent=signals
                    local=w[...,0,None,None]*f+w[...,1,None,None]*g
                    cleared=p+field(constant_power(local,parts(p)))
                    msg=v-cleared
                    memory_mse=(2*msg*(y-cleared)-msg.square()).mean((1,2,3,4))
                    memory_power=msg.square().mean((1,2,3,4))
                row_metrics=torch.stack((total,d.square().mean((1,2,3,4)),mean,power,memory_mse,memory_power),1).cpu().tolist()
                for record_row,values in zip(out[-len(batch):],row_metrics):
                    record_row.update(zip(("direct","energy","max_mean_change","max_power_change","memory_direct","memory_energy"),values))
        scores=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        scores.to_csv(ROOT/"results/matched"/f"increment_reconciliation_{role}_{horizon}_s{seed}_{tag}_{arm}.csv.gz",index=False)
        a=scores[(scores.t>=20)&(scores.t<200)].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print(role,seed,arm,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("fit","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--role",choices=("source","dev"),default="source")
    ap.add_argument("--horizon",type=int,default=200)
    ap.add_argument("--noise-seed",type=int)
    ap.add_argument("--modes",nargs="+")
    args=ap.parse_args()
    configure("cuda")
    if args.task=="fit":
        fit(args.seed,args.modes or FIT_MODES)
    else:
        score(args.seed,args.role,args.modes or ["base",*FIT_MODES,*INTERVENTIONS],args.horizon,args.noise_seed)
