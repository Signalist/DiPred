"""Learn signed temporal error contrasts directly from measured velocity residuals."""
import argparse
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .data import Episodes, ROOT, groups
from .decoder_error_state import perpendicular
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure

MODES=("ordered","uniform","reset","unordered")
BANDS=19
WIDTH=24


def asset(mode,seed,objective="sign"):
    prefix="residual_sign_state" if objective=="sign" else "residual_weighted_sign_state"
    return ROOT/"weights"/f"{prefix}_{mode}_s{seed}.pt"


def temporal(device):
    """Orthonormal zero-mean contrasts on successively divided intervals of 20."""
    intervals=[(0,20)]
    entries=[]
    depth=[]
    level=0
    while intervals:
        children=[]
        for left,right in intervals:
            if right-left<2:
                continue
            mid=(left+right)//2
            a,b=mid-left,right-mid
            z=torch.zeros(20,device=device)
            z[left:mid]=math.sqrt(b/(a*(a+b)))
            z[mid:right]=-math.sqrt(a/(b*(a+b)))
            entries.append(z)
            depth.append(level)
            children.extend(((left,mid),(mid,right)))
        intervals=children
        level+=1
    return torch.stack(entries),torch.tensor(depth,device=device)


def residual_target(p,y):
    ac=p-p.mean(2,keepdim=True)
    e=y-p
    return perpendicular(e-e.mean(2,keepdim=True),ac)


def tiles(v):
    return F.avg_pool2d(v.flatten(1,2),4,4).reshape(len(v),2,20,8,16)


def coefficients(v,basis):
    return torch.einsum("bctyx,kt->bckyx",tiles(v),basis)


def context(x,h,b,p,t,basis,scale):
    fields=[]
    for v in (x,h,p,b-p):
        z=tiles(v)
        local=z.mean(2)
        details=torch.einsum("bctyx,kt->bckyx",z,basis)
        fields.extend((local/.2,details.flatten(1,2)/scale))
    area=fields[0][:,:1]
    yy=torch.linspace(-1,1,8,device=x.device)[None,None,:,None].expand_as(area)
    xx=torch.linspace(-1,1,16,device=x.device)[None,None,None,:].expand_as(area)
    return torch.cat((*fields,yy,xx,torch.full_like(area,t/(80+t))),1)


def scale_from(x):
    return (x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(9.e-6).sqrt()[:,None,None,None]


def mix_order(state,rows,t,basis):
    out=[]
    # Break the temporal labels of the carried message only. Current legal
    # fields and each frame's spatial structure are shared between the arms.
    for s,r in zip(state.reshape(-1,2,BANDS,8,16),rows):
        g=torch.Generator().manual_seed(sample_seed(78379,r["file"],r["start"],t))
        order=torch.randperm(20,generator=g).to(s.device)
        transform=basis[:,order]@basis.T
        out.append(torch.einsum("km,cmyx->ckyx",transform,s))
    return torch.stack(out).flatten(1,2)


class SignFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(163,WIDTH,3,padding=1),nn.GroupNorm(4,WIDTH),nn.SiLU(),
                                   nn.Conv2d(WIDTH,WIDTH,3,padding=2,dilation=2),nn.SiLU())
        self.local=nn.Conv2d(WIDTH,2*BANDS,1)
        self.route=nn.Conv2d(WIDTH,WIDTH,1)
        self.incoming=nn.Conv2d(2*BANDS,WIDTH,3,padding=1,bias=False)
        self.message=nn.Conv2d(WIDTH,2*BANDS,3,padding=1,bias=False)

    def forward(self,x,state,mode,rows,t,basis):
        z=self.encoder(x)
        local=self.local(z)
        if state is None or mode=="reset":
            return local
        if mode=="present":
            state=torch.tanh(local*.5)
        if mode=="unordered":
            state=mix_order(state,rows,t,basis)
        if mode=="uniform":
            # Remove local differences in confidence at fixed squared message
            # energy, separately for each velocity component and release.
            s=state.reshape(len(x),2,BANDS,8,16)
            state=(s.sign()*s.square().mean((2,3,4),keepdim=True).sqrt()).flatten(1,2)
        prior=self.incoming(state)
        return local+self.message(prior*torch.sigmoid(self.route(z)))


def decode(belief,p,scale,basis,depth,w):
    belief=belief.reshape(len(p),2,BANDS,8,16)
    atomic=torch.einsum("bckyx,kt->bctyx",belief*w[:,depth][None,:,:,None,None],basis)
    d=atomic.repeat_interleave(4,3).repeat_interleave(4,4)*scale.unsqueeze(2)
    return perpendicular(d,p-p.mean(2,keepdim=True))


def issue(m,t,seeds):
    p,f=m.gain.predict(t,seeds,"full")
    return m.gain.release(t,p,f,"speed_lead",m.w,"full")


@torch.inference_mode()
def collect(ds,rows,basis,mode=None,net=None,w=None,depth=None,horizon=200):
    """Truth is read after publishing. Only predicted beliefs are carried."""
    m=Observer()
    out=[]
    for batch in groups(rows,6):
        seq=ds.load(batch,horizon)
        x=seq[:,:,:20].contiguous()
        scale=scale_from(x)
        m.gain.begin(x,horizon,"ordered",[r["group"] for r in batch])
        steps=[]
        state=None
        for t in range(0,horizon,20):
            h=m.gain.path.strong.h
            p=issue(m,t,None)
            z=context(x,h,m.gain.path.native.field,p,t,basis,scale)
            if net is not None:
                logits=net(z,state,mode,batch,t,basis)
                state=torch.tanh(logits*.5)
                if t:
                    m.gain.path.strong.h=(p+decode(state,p,scale,basis,depth,w)).contiguous()
            target=coefficients(residual_target(p,seq[:,:,20+t:40+t]),basis)
            ac=coefficients(p-p.mean(2,keepdim=True),basis)
            pac_power=(p-p.mean(2,keepdim=True)).square().mean((2,3,4))
            steps.append((z.half().cpu(),target.cpu(),ac.cpu(),pac_power.cpu()))
        arr=[torch.stack(a,1) for a in zip(*steps)]
        for i,r in enumerate(batch):
            out.append((r,*[a[i] for a in arr],scale[i].cpu()))
    return out


def train_on(data,net,mode,basis,seed,steps,lr,objective):
    x=torch.stack([v[1] for v in data]).cuda().float()
    e=torch.stack([v[2] for v in data]).cuda().flatten(2,3)
    # For the fixed-energy directions +a and -a, physical squared-loss
    # difference is 4*a*e. Weighting the observed sign by |e| targets the
    # sign of the conditional mean. Channel normalizers are fit constants.
    error_unit=e.abs().mean((0,1,3,4)).clamp_min(1.e-10)[None,:,None,None]
    rows=[v[0] for v in data]
    counts=pd.Series([r["re"] for r in rows]).value_counts()
    mass=np.array([1/counts[r["re"]] for r in rows])
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.13)
    for _ in range(steps):
        ids=rng.choice(len(data),12,p=mass/mass.sum())
        batch=[rows[i] for i in ids]
        prior=None
        loss=0
        for j in range(x.size(1)):
            logit=net(x[ids,j],prior,mode,batch,20*j,basis)
            # Residual sign is directly measured on the actual issued history.
            # It is used only in the loss, never as a state or model input.
            target=(e[ids,j]>0).to(logit.dtype)
            if objective=="weighted":
                error_weight=e[ids,j].abs()/error_unit
                score=F.binary_cross_entropy_with_logits(logit,target,weight=error_weight)
            else:
                score=F.binary_cross_entropy_with_logits(logit,target)
            loss+=score*(1 if j else .25)
            prior=torch.tanh(logit*.5)
        opt.zero_grad(set_to_none=True)
        (loss/(x.size(1)-.75)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()


@torch.inference_mode()
def calibrate(data,net,mode,basis,depth):
    n=int(depth.max())+1
    xx=torch.zeros(2,n,n,device="cuda",dtype=torch.float64)
    xy=torch.zeros(2,n,device="cuda",dtype=torch.float64)
    counts=pd.Series([v[0]["re"] for v in data]).value_counts()
    audit=[]
    for batch in groups(data,6):
        rows=[v[0] for v in batch]
        z,e,ac,power,s=[torch.stack([v[i] for v in batch]).cuda().float() for i in range(1,6)]
        weights=z.new_tensor([1/counts[r["re"]] for r in rows])
        state=None
        for j in range(z.size(1)):
            logits=net(z[:,j],state,mode,rows,20*j,basis)
            state=torch.tanh(logits*.5)
            if not j:
                continue
            p=state.reshape(len(z),2,BANDS,8,16)*s.unsqueeze(2)
            # Compact exact Gram of the published per-scale fields after
            # removing their projection on the issued AC, including cross terms.
            norm=[]
            overlap=[]
            cross=[]
            for k in range(n):
                keep=depth==k
                v=p[:,:,keep]
                norm.append(v.square().sum(2).mean((2,3))/20)
                overlap.append((v*ac[:,j,:,keep]).sum(2).mean((2,3))/20)
                cross.append((v*e[:,j,:,keep]).sum(2).mean((2,3))/20)
            norm,overlap,cross=[torch.stack(a,-1) for a in (norm,overlap,cross)]
            gram=torch.diag_embed(norm)-overlap.unsqueeze(-1)*overlap.unsqueeze(-2)/power[:,j,:,None,None].clamp_min(1.e-20)
            xx+=(gram*weights[:,None,None,None]).sum(0)
            xy+=(cross*weights[:,None,None]).sum(0)
            truth=(e[:,j]>0).float()
            prob=torch.sigmoid(logits.reshape_as(truth))
            for i,r in enumerate(rows):
                conf=(prob[i]-.5).abs().flatten()
                hit=((prob[i]>.5)==(truth[i]>0)).float().flatten()
                cut=conf.median()
                audit.append(dict(file=r["file"],condition=r["re"],start=r["start"],t=20*j,
                                  sign_accuracy=float(hit.mean()),high=float(hit[conf>=cut].mean()),
                                  low=float(hit[conf<cut].mean()),brier=float((prob[i]-truth[i]).square().mean())))
    w=torch.linalg.solve(xx+torch.diag_embed(.12*xx.diagonal(dim1=-2,dim2=-1)+1.e-14),xy.unsqueeze(-1)).squeeze(-1)
    return w.clamp_min(0).float(),pd.DataFrame(audit)


def fit(seed,modes,steps,objective):
    ds=Episodes("dipred","fit")
    basis,depth=temporal("cuda")
    torch.testing.assert_close(basis.double()@basis.double().T,
                               torch.eye(BANDS,device="cuda",dtype=torch.float64),rtol=1.e-6,atol=1.e-6)
    reserved=set(sorted({r["re"] for r in ds.rows})[1::3])
    # Dense phase coverage, stratified only by file and a registered seed.
    rows=[]
    for r in ds.rows:
        g=np.random.default_rng(sample_seed(seed,r["file"],0,0))
        offset=int(g.integers(80))
        rows.extend(dict(r,start=s) for s in range(offset,r["frames"]-219,80))
    train_rows=[r for r in rows if r["re"] not in reserved]
    cal_rows=[r for r in rows if r["re"] in reserved]
    data=collect(ds,rows,basis)
    src=[v for v in data if v[0]["re"] not in reserved]
    cal=[v for v in data if v[0]["re"] in reserved]
    for mode in modes:
        torch.manual_seed(seed)
        net=SignFilter().cuda()
        train_on(src,net,mode,basis,seed,steps,.0015,objective)
        w,_=calibrate(cal,net,mode,basis,depth)
        train_current=collect(ds,train_rows,basis,mode,net,w,depth)
        train_on(train_current,net,mode,basis,seed+411,max(32,steps//3),.00035,objective)
        cal_current=collect(ds,cal_rows,basis,mode,net,w,depth)
        w,a=calibrate(cal_current,net,mode,basis,depth)
        torch.save(dict(net=net.state_dict(),w=w,fit_files=sorted({r["file"] for r in train_rows}),
                        calibration_files=sorted({r["file"] for r in cal_rows}),steps=steps,seed=seed,
                        basis=basis,depth=depth,objective=objective),
                   asset(mode,seed,objective))
        prefix="residual_sign" if objective=="sign" else "residual_weighted_sign"
        a.to_csv(ROOT/"results"/f"{prefix}_cal_{mode}_s{seed}.csv.gz",index=False)
        print("direct sign training",mode,seed,w.tolist(),a[["sign_accuracy","high","low"]].mean().to_dict(),flush=True)
        del train_current,cal_current


class Forecast:
    def __init__(self,mode,seed,objective="sign"):
        self.m=Observer()
        train_mode="ordered" if mode in ("base","clear","flat_trust","once","replace") else mode
        ck=torch.load(asset(train_mode,seed,objective),map_location="cuda")
        self.net=SignFilter().cuda().eval()
        self.net.load_state_dict(ck["net"])
        self.basis,self.depth,self.w=ck["basis"],ck["depth"],ck["w"]
        self.mode=mode

    def begin(self,x,horizon):
        self.x=x
        self.scale=scale_from(x)
        self.state=None
        self.m.gain.begin(x,horizon,"ordered")

    def step(self,t,rows,noise):
        h=self.m.gain.path.strong.h
        p=issue(self.m,t,seeds_for(rows,noise,t))
        if self.mode=="base":
            return p,p,None
        z=context(self.x,h,self.m.gain.path.native.field,p,t,self.basis,self.scale)
        action={"clear":"reset","flat_trust":"uniform","once":"ordered","replace":"present"}.get(self.mode,self.mode)
        logits=self.net(z,self.state,action,rows,t,self.basis)
        s=torch.tanh(logits*.5)
        if self.mode!="once" or self.state is None:
            self.state=s
        if t==0:
            return p,p,s
        d=decode(s,p,self.scale,self.basis,self.depth,self.w)
        v=(p+d).contiguous()
        self.m.gain.path.strong.h=v
        return v,p,s


@torch.inference_mode()
def score(seed,modes,horizon,noise,objective):
    ds=Episodes("dipred","dev")
    for mode in modes:
        model=Forecast(mode,seed,objective)
        out=[]
        for rows in groups(ds.cases(horizon,"dev"),4):
            s=ds.load(rows,horizon)
            model.begin(s[:,:,:20].contiguous(),horizon)
            for t in range(0,horizon,20):
                v,p,belief=model.step(t,rows,noise)
                if not v.isfinite().all():
                    raise RuntimeError((seed,mode,t))
                y=s[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",mode,rows,t,v,y)
                d=v-p
                z=torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),d.square().mean((1,2,3,4)),
                               d.mean(2).abs().amax((1,2,3))),1).cpu().tolist()
                if belief is not None:
                    value=coefficients(residual_target(p,y),model.basis).flatten(1,2)
                    label=value>0
                    conf=belief.abs().flatten(1)
                    hit=((belief>0)==label).float().flatten(1)
                    high=conf>=conf.median(1,keepdim=True).values
                    prob=(belief+1)*.5
                    reliability=torch.stack((hit.mean(1),(hit*high).sum(1)/high.sum(1).clamp_min(1),
                                             (hit*~high).sum(1)/(~high).sum(1).clamp_min(1),
                                             (prob-label.float()).square().flatten(1).mean(1),
                                             (hit*value.abs().flatten(1)).sum(1)/value.abs().flatten(1).sum(1).clamp_min(1.e-18)),1).cpu().tolist()
                else:
                    reliability=[(float("nan"),)*5 for _ in rows]
                for row,a,bins in zip(out[-len(rows):],z,reliability):
                    row.update(zip(("direct","energy","max_time_mean"),a))
                    row.update(zip(("sign_accuracy","high_conf_accuracy","low_conf_accuracy","brier","weighted_sign_accuracy"),bins))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        prefix="residual_sign" if objective=="sign" else "residual_weighted_sign"
        df.to_csv(ROOT/"results/matched"/f"{prefix}_dev_{horizon}_s{seed}_{tag}_{mode}.csv.gz",index=False)
        a=df[(df.t>=20)&(df.t<200)].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print("sign rollout",seed,mode,horizon,tag,a.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("fit","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--steps",type=int,default=280)
    ap.add_argument("--horizon",type=int,default=400)
    ap.add_argument("--noise-seed",type=int)
    ap.add_argument("--modes",nargs="+")
    ap.add_argument("--objective",choices=("sign","weighted"),default="sign")
    a=ap.parse_args()
    configure("cuda")
    if a.task=="fit":
        fit(a.seed,a.modes or MODES,a.steps,a.objective)
    else:
        score(a.seed,a.modes or ["base",*MODES,"clear","flat_trust","once"],a.horizon,a.noise_seed,a.objective)
