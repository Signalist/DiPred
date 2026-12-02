"""Distill the propagated even noise response into a one-trajectory, lagged error update."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .decoder_error_state import perpendicular
from .even_response_probe import Counterfactual, issued
from .inflow_observability import Observer
from .metrics import record
from .refinement_response import seeds_for
from .single_diffusion import sample_seed
from wake_audit.evaluate import configure


MODES=("joint","fixed","diagonal","fields","current","truth","initial")
NSTATE=8
CLUSTERS=12


def asset(seed):
    return ROOT/"weights"/f"even_moment_student_s{seed}.pt"


def blocks(v):
    return v.reshape(len(v),2,4,5,32,64).mean(3).flatten(1,2)


def wave(v):
    return v-v.mean(2,keepdim=True)


def inputs(x,h,b,p,t):
    compact=torch.cat((blocks(x),blocks(h),blocks(p),blocks(b-p)),1)
    smooth=F.avg_pool2d(compact,5,1,2,count_include_pad=False)
    pad=F.pad(smooth,(2,2,2,2),mode="replicate")
    gx=pad[:,:,2:-2,4:]-pad[:,:,2:-2,:-4]
    gy=pad[:,:,4:,2:-2]-pad[:,:,:-4,2:-2]
    speed=x.square().mean((1,2,3,4)).sqrt().view(-1,1,1,1).expand(-1,1,32,64)
    y=torch.linspace(-1,1,32,device=x.device)[None,None,:,None].expand(len(x),1,-1,64)
    xx=torch.linspace(-1,1,64,device=x.device)[None,None,None,:].expand_as(y)
    age=torch.full_like(y,t/(80+t))
    return torch.cat((compact,smooth,gx,gy,speed,y,xx,age),1)


def pixels(v,idx=None):
    v=v.flatten(2).transpose(1,2)
    return v if idx is None else v.index_select(1,idx)


def solve(x,y,mass,ridge):
    x,y,mass=x.double(),y.double(),mass.double()
    total=mass.sum()
    mean=(mass[:,None]*x).sum(0)/total
    intercept=(mass[:,None]*y).sum(0)/total
    sx=((x-mean).square()*mass[:,None]).sum(0).div(total).clamp_min(1.e-22).sqrt()
    z=(x-mean)/sx
    gram=(z.T*mass)@z/total
    cov=(z.T*mass)@(y-intercept)/total
    w=torch.linalg.solve(gram+ridge*torch.eye(len(gram),device=x.device,dtype=x.dtype),cov)/sx[:,None]
    return w.float(),(intercept-mean@w).float()


def linear(x,rule):
    return x@rule[0]+rule[1]


def triangle(a):
    i,j=torch.triu_indices(NSTATE,NSTATE,device=a.device)
    return a[...,i,j]


def correlation(a):
    sd=a.diagonal().clamp_min(1.e-20).sqrt()
    return a/sd[:,None]/sd


def moment_observer(z,mu,cov,mass,seed):
    coef=solve(z,mu,mass,.12)
    w=mass/mass.sum()
    mean=(z*w[:,None]).sum(0)
    scale=((z-mean).square()*w[:,None]).sum(0).clamp_min(1.e-10).sqrt()
    u=((z-mean)/scale).clamp(-5,5)
    gen=torch.Generator(device=z.device).manual_seed(seed)
    centers=u[torch.multinomial(w,CLUSTERS,generator=gen)].clone()
    for _ in range(12):
        dist=torch.cdist(u,centers).square()/z.size(-1)
        nearest=dist.argmin(1)
        assign=F.one_hot(nearest,CLUSTERS).to(w.dtype)*w[:,None]
        count=assign.sum(0)
        centers=torch.where(count[:,None]>1.e-8,assign.T@u/count.clamp_min(1.e-8)[:,None],centers)
    dist=torch.cdist(u,centers).square()/z.size(-1)
    probs=torch.softmax(-dist/.30,1)*w[:,None]
    pooled=(probs.T@cov.flatten(1))/probs.sum(0).clamp_min(1.e-12)[:,None]
    fixed=correlation((w[:,None]*cov.flatten(1)).sum(0).reshape(NSTATE,NSTATE))
    return dict(coef=coef,mean=mean,scale=scale,centers=centers,cov=pooled,correlation=fixed)


def moments(z,observer):
    shape=z.shape[:-1]
    v=z.reshape(-1,z.size(-1))
    whiten=((v-observer["mean"])/observer["scale"]).clamp(-5,5)
    dist=torch.cdist(whiten,observer["centers"]).square()/v.size(-1)
    mix=torch.softmax(-dist/.30,1)
    cov=(mix@observer["cov"]).reshape(*shape,NSTATE,NSTATE)
    return linear(z,observer["coef"]),cov


def features(now,previous,mean,cov,fixed,mode):
    if mode=="current":
        return now
    # All covariance alternatives preserve the same local marginal variances.
    sigma=cov.diagonal(dim1=-2,dim2=-1).clamp_min(1.e-20).sqrt()
    if mode=="fixed":
        cov=sigma[...,None]*fixed*sigma[...,None,:]
    elif mode=="diagonal":
        cov=torch.diag_embed(sigma.square())
    elif mode=="fields":
        # Same physical-time products and state dimension, using only the
        # previous strong forecast's visible four time blocks per component.
        v=previous[...,16:24]
        v=(v.reshape(*v.shape[:-1],2,4)-v.reshape(*v.shape[:-1],2,4).mean(-1,keepdim=True)).reshape_as(v)
        cov=v.unsqueeze(-1)*v.unsqueeze(-2)
        mean=v
    q=triangle(cov)
    physical=torch.stack((torch.ones_like(now[...,0]),now[...,128],now[...,129],
                          now[...,130],now[...,131]),-1)
    return torch.cat((now,mean,(q.unsqueeze(-1)*physical.unsqueeze(-2)).flatten(-2)),-1)


def source(seed):
    ds=Episodes("dipred","fit")
    model=Observer()
    model.gain.path.native=Counterfactual(model.gain.path.native.native)
    rows=ds.cases(200,"fit",seed)
    rows=[r for file in sorted({r["file"] for r in rows})
          for r in [v for v in rows if v["file"]==file][::2]]
    data=[]
    native=model.gain.path.native
    # Capture the actual uncorrected field for the parent and the reference child.
    old=native.draw
    def observe(*args,**kwargs):
        field,extra=old(*args,**kwargs)
        native.field=field
        return field,extra
    native.draw=observe
    for batch in groups(rows,4):
        s=ds.load(batch,200)
        x=s[:,:,:20].contiguous()
        model.gain.begin(x,200,"ordered",[r["group"] for r in batch])
        for t in range(0,200,20):
            h=model.gain.path.strong.h
            p=issued(model,h,t,batch)
            if t not in (20,80,140):
                continue
            src=inputs(x,h,native.field,p,t)
            c=issued(model,p,t+20,batch)
            now=inputs(x,p,native.field,c,t+20)
            draws=[]
            for j in range(2):
                # Independent pairs from the earlier source discriminator.
                noise=735157+seed+551*j
                a,b=[issued(model,h,t,batch,noise,k) for k in (1,-1)]
                aa,bb=[issued(model,v,t+20,batch) for v in (a,b)]
                z=blocks((a-b)*.5)
                draws.append((blocks((a+b)*.5-p),z,(aa+bb)*.5-c))
            model.gain.path.strong.h=p
            gen=torch.Generator().manual_seed(sample_seed(seed,batch[0]["file"],batch[0]["start"],t))
            idx=torch.randperm(2048,generator=gen)[:256].cuda()
            mu=(draws[0][0]+draws[1][0])*.5
            values=[pixels(d[1],idx) for d in draws]
            cov=sum(v.unsqueeze(-1)*v.unsqueeze(-2) for v in values)*.5
            future=s[:,:,t+40:t+60]
            teacher=perpendicular(wave((draws[0][2]+draws[1][2])*.5),wave(c))
            truth=perpendicular(wave(future-c),wave(c))
            items=[pixels(src,idx),pixels(now,idx),pixels(mu,idx),cov,
                   pixels(teacher.flatten(1,2),idx),pixels(truth.flatten(1,2),idx)]
            for i,r in enumerate(batch):
                data.append((r,[v[i].cpu() for v in items]))
    return data


def matrices(data):
    counts=pd.Series([r["re"] for r,items in data]).value_counts()
    arrays=[torch.cat([items[k] for r,items in data]).cuda() for k in range(6)]
    mass=torch.tensor([1/counts[r["re"]] for r,items in data],device="cuda",dtype=torch.float32).repeat_interleave(len(data[0][1][0]))
    return (*arrays,mass)


@torch.inference_mode()
def fit(seed):
    tic=time.perf_counter()
    data=source(seed)
    held=set(sorted({r["re"] for r,v in data})[1::3])
    src=[item for item in data if item[0]["re"] not in held]
    cal=[item for item in data if item[0]["re"] in held]
    names=sorted({(r["re"],r["file"]) for r,v in src})
    folds=[]
    for regime in sorted({a for a,b in names}):
        folds.extend([b for a,b in names if a==regime][::2])
    foldset=set(folds)
    whole=matrices(src)
    observer=moment_observer(whole[0],whole[2],whole[3],whole[-1],seed)
    training={mode:[] for mode in MODES if mode!="initial"}
    for side in (True,False):
        train=matrices([i for i in src if (i[0]["file"] in foldset)!=side])
        prior,now,mu,cov,teacher,truth,mass=matrices([i for i in src if (i[0]["file"] in foldset)==side])
        other=moment_observer(train[0],train[2],train[3],train[-1],seed)
        m,q=moments(prior,other)
        for mode,pieces in training.items():
            z=features(now,prior,m,q,other["correlation"],mode)
            pieces.append((z,truth if mode=="truth" else teacher,mass))
    reg={}
    for mode,pieces in training.items():
        reg[mode]=solve(*(torch.cat([v[i] for v in pieces]) for i in range(3)),ridge=.18)
    prior,now,mu,cov,teacher,truth,mass=matrices(cal)
    m,q=moments(prior,observer)
    gains={}
    metrics=[]
    for mode in reg:
        z=features(now,prior,m,q,observer["correlation"],mode)
        v=linear(z,reg[mode])
        power=(v.square().mean(-1)*mass).sum()
        align=((v*truth).mean(-1)*mass).sum()
        # Conservative denominator before the final orthogonal projection.
        gains[mode]=float((align/power.clamp_min(1.e-18)).clamp(0.,1.5))
        rel=1-((v-teacher).square().mean(-1)*mass).sum()/(teacher.square().mean(-1)*mass).sum()
        metrics.append(dict(mode=mode,gain=gains[mode],held_teacher_r2=float(rel)))
    torch.save(dict(observer=observer,reg=reg,gains=gains,seed=seed,held=sorted(held),
                    fit_files=sorted({r["file"] for r,d in src}),calibration_files=sorted({r["file"] for r,d in cal}),
                    fold_files=sorted(foldset),seconds=time.perf_counter()-tic),asset(seed))
    pd.DataFrame(metrics).to_csv(ROOT/"results"/f"even_moment_fit_s{seed}.csv",index=False)
    print("student",seed,metrics,round(time.perf_counter()-tic,1),flush=True)


class Student:
    def __init__(self,seed,mode):
        self.base=Observer()
        self.mode=mode
        self.ck=torch.load(asset(seed),map_location="cuda")

    def begin(self,x,horizon,excluded=None):
        self.x=x
        self.base.gain.begin(x,horizon,"ordered",excluded)
        self.prev=None

    def step(self,t,seeds):
        h=self.base.gain.path.strong.h
        p,f=self.base.gain.predict(t,seeds,"full")
        p=self.base.gain.release(t,p,f,"speed_lead",self.base.w,"full")
        if self.mode=="base":
            return p,p
        now=pixels(inputs(self.x,h,self.base.gain.path.native.field,p,t))
        obs=self.ck["observer"]
        state=moments(now,obs) if self.mode not in ("current","fields") else (None,None)
        previous=self.prev
        if self.mode!="initial" or self.prev is None:
            self.prev=(now,*state)
        if t<40:
            return p,p
        mode="joint" if self.mode=="initial" else self.mode
        if mode=="fields":
            # Construct a placeholder with the expected shape; this comparator
            # replaces all moment components with visible velocity products.
            m=now[...,:8]
            q=m.unsqueeze(-1)*m.unsqueeze(-2)
            z=features(now,previous[0],m,q,None,mode)
        elif mode=="current":
            z=now
        else:
            z=features(now,*previous,obs["correlation"],mode)
        pred=linear(z,self.ck["reg"][mode]).transpose(1,2).reshape_as(p)*self.ck["gains"][mode]
        d=perpendicular(wave(pred),wave(p))
        v=(p+d).contiguous()
        self.base.gain.path.strong.h=v
        return v,p


@torch.inference_mode()
def evaluate(seed,modes,horizon,noise):
    ds=Episodes("dipred","dev")
    cases=ds.cases(horizon,"dev")
    for mode in modes:
        model=Student(seed,mode)
        out=[]
        for batch in groups(cases,4):
            s=ds.load(batch,horizon)
            model.begin(s[:,:,:20].contiguous(),horizon)
            for t in range(0,horizon,20):
                v,p=model.step(t,seeds_for(batch,noise,t))
                if not v.isfinite().all():
                    raise RuntimeError((seed,mode,t))
                y=s[:,:,20+t:40+t]
                record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                d=v-p
                a=torch.stack(((2*d*(y-p)-d.square()).mean((1,2,3,4)),d.square().mean((1,2,3,4)),
                               d.mean(2).abs().amax((1,2,3))),1).cpu().tolist()
                for r,val in zip(out[-len(batch):],a):
                    r.update(zip(("direct","energy","max_time_mean"),val))
        df=pd.DataFrame(out)
        tag="zero" if noise is None else str(noise)
        df.to_csv(ROOT/"results/matched"/f"decoder_forecast_even_dev_{horizon}_s{seed}_{tag}_{mode}.csv.gz",index=False)
        stat=df[df.t>=20].groupby(["condition","file"])[["mse","direct"]].mean().groupby("condition").mean().mean()
        print("single-path student",seed,mode,horizon,tag,stat.to_dict(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("fit","score"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--modes",nargs="+",choices=("base",*MODES),default=["base",*MODES])
    ap.add_argument("--horizon",type=int,default=400)
    ap.add_argument("--noise-seed",type=int)
    args=ap.parse_args()
    configure("cuda")
    if args.task=="fit":
        fit(args.seed)
    else:
        evaluate(args.seed,args.modes,args.horizon,args.noise_seed)
