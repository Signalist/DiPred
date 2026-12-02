"""Carry identified oscillatory velocity errors across consecutive DiPred releases."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .metrics import record
from .probability_transport import Moments, directional, wave
from .refinement_response import Path as Strong, seeds_for
from wake_audit.evaluate import configure

MODES=("ordered","standing","opposite_rotation","reset","initial_only")
N=6


def asset(mode,seed):
    return ROOT/"weights"/f"phase_increment_{mode}_s{seed}.pt"


def encode(v):
    return torch.fft.rfft2(F.pad(v,(16,16,8,8)),norm="ortho")


def decode(z):
    return torch.fft.irfft2(z,s=(48,96),norm="ortho")[...,8:40,16:80]


class MeasuredWaves:
    def __init__(self,x,mode):
        ny,nx=48,96
        ky=(2*torch.pi*torch.fft.fftfreq(ny,device=x.device))[:,None]
        kx=(2*torch.pi*torch.fft.rfftfreq(nx,device=x.device))[None,:]
        k2=ky.square()+kx.square()
        mask=(k2>0)&(k2<1.7**2)
        # Angular frequencies measured only from changes observed within X0.
        # The physical advective velocity resolves the sign of weak frequencies.
        speed=x.mean((2,3,4))
        kinematic=-(.02/.003421664)*(speed[:,0,None,None]*kx-speed[:,1,None,None]*ky)
        kinematic=kinematic.clamp(-1.3,1.3)
        z=encode(x)
        inc=z[:,:,2:]-z[:,:,:-2]
        past,new=inc[:,:,:-2],inc[:,:,2:]
        cross=(new*past.conj()).sum((1,2))
        den=(new.abs().square().sum((1,2))*past.abs().square().sum((1,2))).sqrt().clamp_min(1e-12)
        obs=cross/den
        coh=obs.abs().clamp(0,1)
        prior=torch.polar(torch.ones_like(kinematic),2*kinematic)
        omega=kinematic+.5*(obs*prior.conj()).angle()*coh
        omega=omega.clamp(-1.45,1.45)
        if mode=="opposite_rotation":omega=-omega
        self.omega=omega
        self.mask=mask[None,None]
        self.decay=(.45+.50*coh)[:,None]*self.mask
        pre=torch.arange(-19,1,device=x.device,dtype=x.dtype)
        post=pre+20
        def phases(t):
            arg=omega[:,None,None]*t[None,None,:,None,None]
            return torch.polar(torch.ones_like(arg),arg)
        self.history=phases(pre)
        self.future=phases(post)
        self.propagator=self.future.real.to(self.future.dtype) if mode=="standing" else self.future
        self.rotation=self.propagator[:,:,-1]*self.decay
        self.initial=self.amplitude(z,self.history)
        self.state=self.initial
        self.first_drive=None

    def amplitude(self,z,basis):
        # Joint fit with a nuisance constant. Only the nonzero-frequency
        # coefficient is decoded. The batch has one independent measured prefix.
        e=basis-basis.mean(2,keepdim=True)
        ident=e.abs().square().sum(2)
        return (z*e.conj()).sum(2)*self.mask/(ident+1.6)

    def features(self,h,b,p,t,mode):
        m=self.amplitude(encode(h),self.history)
        bp=self.amplitude(encode(b),self.future)
        pp=self.amplitude(encode(p),self.future)
        if t==0:
            self.first_drive=(self.initial-pp,bp-pp)
            self.state=self.initial*self.rotation
            return None
        state=self.state
        if mode=="reset":state=m
        if mode=="initial_only":
            # This control sees exactly the first release and initial measured
            # spectrum. Subsequent predictions depend on the elapsed lead.
            count=t//20
            advance=self.rotation.pow(count)
            carry=self.first_drive[0]*advance
            rebound=self.initial*advance
            current=self.first_drive[1]*advance
        else:
            carry=state-m
            rebound=m-pp
            current=bp-pp
        # Complex quadrature rotates the physically indexed signed field.
        # The readout can combine phase lag and in-phase mode error.
        values=torch.stack([carry,rebound,current,1j*carry,1j*rebound,1j*current],-1)
        oscillation=self.propagator.unsqueeze(-1)*values.unsqueeze(2)
        image=decode(oscillation.movedim(-1,2)).movedim(2,-1)
        return image

    def advance(self,v,t,mode):
        if t and mode!="initial_only":
            actual=self.amplitude(encode(v),self.history)
            # The estimate lives at the end of the released physical window.
            self.state=.5*(self.rotation*self.state+actual)


class OrbitPath:
    def __init__(self,mode,calibrated=False):
        self.calibrated=calibrated
        if calibrated:
            from .calibrated_modes import SignedGain,file as gain_file
            from .stacked_transport import IssuedDraw
            self.gain=SignedGain()
            self.base=self.gain.path
            self.weights=torch.load(gain_file("ordered","speed_lead",42),map_location="cuda")["w"]
            self.base.native=IssuedDraw(self.base.native.native)
        else:
            self.base=Strong()
        self.mode=mode

    def begin(self,x,horizon,exc=None):
        if self.calibrated:self.gain.begin(x,horizon,"ordered",exc)
        else:self.base.begin(x,horizon,exc)
        self.waves=MeasuredWaves(x,self.mode)
        self.speed=x.square().sum(1).mean((1,2,3)).clamp_min(1e-12).sqrt()
        self.radius=wave(x).square().mean((2,3,4),keepdim=True).sqrt().clamp_min(.001)

    def step(self,t,w,action="full",seeds=None):
        old=self.base.strong
        h=old.h
        if self.calibrated:
            p,fields=self.gain.predict(t,seeds,"full")
            p=self.gain.release(t,p,fields,"speed_lead",self.weights,"full")
            b=self.base.native.field
        else:
            b,_=self.base.native.draw(h,seeds)
            p=old.step(t,b,self.base.gains)[0]
        f=self.waves.features(h,b,p,t,self.mode)
        if not t:return p,p,None,None
        age=self.speed.new_full(self.speed.shape,t/(80+t))
        speed=(self.speed/.2).log().clamp(-2,2)
        q=torch.stack((torch.ones_like(speed),age,speed,age*speed),-1)
        delta=torch.zeros_like(p)
        if w is not None:
            delta=torch.einsum("bctyxk,cqk,bq->bctyx",f,w,q)
            rms=delta.square().mean((2,3,4),keepdim=True).clamp_min(1e-14).sqrt()
            delta=delta*(self.radius/rms).clamp(max=1)
        mean=delta.mean(2,keepdim=True)
        if action=="mean_only":delta=mean.expand_as(delta)
        if action=="wave_only":delta=wave(delta)
        if action in ("signed","minus","energy"):
            a=wave(p)
            d=directional(delta,a)
            if action=="energy":
                axes=(2,3,4)
                d=a*((1+d.square().sum(axes,keepdim=True)/a.square().sum(axes,keepdim=True).clamp_min(1e-15)).sqrt()-1)
            delta=mean-d if action=="minus" else mean+d
        if action=="early" and t>=40:delta=torch.zeros_like(delta)
        if action=="off":delta=torch.zeros_like(delta)
        old.h=(p+delta).contiguous()
        self.waves.advance(old.h,t,self.mode)
        return old.h,p,f,q


class PhaseForecast:
    def __init__(self,mode="ordered",seed=42):
        self.model=OrbitPath(mode,calibrated=True)
        self.w=torch.load(asset(mode,seed),map_location="cuda")["w"]

    @torch.inference_mode()
    def forecast(self,x,horizon,rows=None,noise=None,action="full",observe=None):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not x.is_cuda or x.dtype!=torch.float32 or not len(x) or horizon%20 or not 20<=horizon<=960:
            raise ValueError("expected CUDA float32 [batch,2,20,32,64] with a complete 20-frame horizon through 960")
        if rows is None:rows=[dict(file=str(i),start=0) for i in range(len(x))]
        if len(rows)!=len(x):raise ValueError("one random stream key per release")
        self.model.begin(x,horizon)
        out=[]
        for t in range(0,horizon,20):
            h=self.model.base.strong.h
            v,p,_,_=self.model.step(t,self.w,action,seeds_for(rows,noise,t))
            if observe is not None:observe(t,h,v,p)
            out.append(v)
        return torch.cat(out,2)


class DynamicMoments(Moments):
    """Least squares after removing a time-constant residual from each trained rollout."""
    def __init__(self):
        super().__init__(N)

    def begin(self):
        self.length=0
        self.fs=self.ys=None

    def update(self,f,q,y,mass):
        super().add(f,q,y,mass)
        expanded=torch.einsum("bcyxk,bq->bcyxqk",f.sum(2),q).flatten(-2)
        labels=y.sum(2)
        self.fs=expanded if self.fs is None else self.fs+expanded
        self.ys=labels if self.ys is None else self.ys+labels
        self.length+=y.size(2)

    def finish(self,mass):
        f=self.fs.flatten(2,-2)
        gram=f.transpose(-1,-2)@f
        rhs=(f.transpose(-1,-2)@self.ys.flatten(2).unsqueeze(-1)).squeeze(-1)
        self.xx-=torch.einsum("bcij,b->cij",gram,mass/self.length)
        self.xy-=torch.einsum("bci,b->ci",rhs,mass/self.length)


@torch.inference_mode()
def run(mode,seed,task,epochs,horizon,actions,calibrated=False):
    training=task=="fit"
    ds=Episodes("dipred","fit" if training else "dev")
    rows=ds.cases(horizon,"fit" if training else "dev",seed)
    counts=pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    if training and calibrated:raise ValueError("the transfer holds the fitted phase layer fixed")
    model=OrbitPath(mode,calibrated)
    start=time.perf_counter()
    w=None if training else torch.load(asset(mode,seed),map_location="cuda")["w"]
    for epoch in range(epochs if training else 1):
        stats=DynamicMoments() if training else None
        for action in (["full"] if training else actions):
            out=[]
            for batch in groups(rows,4):
                s=ds.load(batch,horizon)
                x=s[:,:,:20].contiguous()
                model.begin(x,horizon,[r["group"] for r in batch] if training else None)
                mass=x.square().mean((1,2,3,4)).clamp_min(1.e-8).rsqrt()/x.new_tensor([counts[r["re"]] for r in batch])
                if training:stats.begin()
                for t in range(0,horizon,20):
                    v,p,f,q=model.step(t,w,action)
                    y=s[:,:,20+t:40+t]
                    if training and t:stats.update(f,q,y-p,mass)
                    if not training:record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                if training:stats.finish(mass)
            if not training:
                a=pd.DataFrame(out)
                tag="phase_increment_stacked" if calibrated else "phase_increment"
                a.to_csv(ROOT/"results/matched"/f"{tag}_dev_{horizon}_{mode}_s{seed}_{action}.csv.gz",index=False)
                print("development phase",tag,mode,action,[a[(a.t>=lo)&(a.t<hi)].groupby(["condition","file"]).mse.mean().groupby("condition").mean().mean() for lo,hi in [(0,200),(20,200),(160,200),(0,horizon)]],flush=True)
        if training:
            w=stats.solve()
            torch.save(dict(w=w.cpu(),mode=mode,seed=seed,epochs=epoch+1,horizon=horizon,source_files=sorted({r["file"] for r in rows}),
                            seconds=time.perf_counter()-start,objective="time-demeaned remaining error per complete source episode"),
                       asset(mode,seed))
            print("fit phase",mode,epoch+1,round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--modes",nargs="+",choices=MODES,default=["ordered"])
    p.add_argument("--actions",nargs="+",choices=("full","signed","minus","energy","mean_only","wave_only"),default=["full"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=200)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--calibrated",action="store_true")
    args=p.parse_args()
    configure("cuda")
    for m in args.modes:run(m,args.seed,args.task,args.epochs,args.horizon,args.actions,args.calibrated)
