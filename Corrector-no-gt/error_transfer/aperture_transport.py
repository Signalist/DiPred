"""Propagate measured velocity tendencies only while upstream observations support the path."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .calibrated_modes import SignedGain, file as gain_file
from .data import Episodes, ROOT, groups
from .metrics import record
from .probability_transport import wave
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure

MODES=("ordered","eulerian","opposite","reset","trusted","fixed_trust","initial_only")


def asset(mode,seed):
    return ROOT/"weights"/f"aperture_transport_{mode}_s{seed}.pt"


def tendency(a):
    return (a[:,:,-3:].mean(2)-a[:,:,-7:-4].mean(2))/4


class Aperture:
    def __init__(self,mode):
        self.mode=mode
        self.path=SignedGain()
        self.path.path.native=IssuedDraw(self.path.path.native.native)
        self.weights=torch.load(gain_file("ordered","speed_lead",42),map_location="cuda")["w"]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,32,device="cuda"),torch.linspace(-1,1,64,device="cuda"),indexing="ij")
        self.grid=torch.stack((xx,yy),-1)
        self.unit=torch.tensor([2/63,-2/31],device="cuda")[None,:,None,None]*(.02/.003421664)

    def trace(self,velocity,steps):
        n=len(velocity)
        pos=self.grid[None].expand(n,-1,-1,-1)
        valid=pos.new_ones(n,32,64)
        flow=F.avg_pool2d(velocity,5,stride=1,padding=2,count_include_pad=False)*self.unit
        coords=[]
        inside=[]
        for _ in range(steps):
            speed=F.grid_sample(flow,pos,align_corners=True,padding_mode="border")
            pos=pos-speed.permute(0,2,3,1)
            valid=valid*(pos.abs().amax(-1)<=1)
            coords.append(pos)
            inside.append(valid)
        return torch.stack(coords,1),torch.stack(inside,1)[:,None]

    @staticmethod
    def pull(field,coords):
        n,l,ny,nx,_=coords.shape
        expanded=field[:,None].expand(-1,l,-1,-1,-1).reshape(-1,field.size(1),ny,nx)
        moved=F.grid_sample(expanded,coords.reshape(-1,ny,nx,2),align_corners=True,padding_mode="zeros")
        return moved.reshape(n,l,field.size(1),ny,nx).transpose(1,2)

    def begin(self,x,horizon,excluded):
        self.path.begin(x,horizon,"ordered",excluded)
        self.x=x
        self.reference_flow=x.mean(2)
        self.support=x.new_ones(len(x),1,32,64)
        self.state=tendency(x)
        self.initial_wave=wave(x)
        self.radius=wave(x).square().mean((2,3,4),keepdim=True).sqrt().clamp_min(.001)
        # Check prediction of an observed tendency at the end of X0 from the
        # first 12 frames. This quantity routes two distinct state estimates.
        coords,inside=self.trace(x[:,:,:12].mean(2),8)
        moved=self.pull(tendency(x[:,:,:12]),coords[:,-1:])[:,:,0]
        target=self.state
        def smooth(z):return F.avg_pool2d(z,7,stride=1,padding=3,count_include_pad=False)
        product=smooth((moved*target).sum(1,keepdim=True))
        energy=(smooth(moved.square().sum(1,keepdim=True))*smooth(target.square().sum(1,keepdim=True))).clamp_min(1e-18).sqrt()
        self.confidence=(product/energy).clamp(0,1)*inside[:,:,-1]

    def clocks(self,h,t):
        # All ablations use the same forward footprint. Thus a change in area
        # alone cannot explain the forward-vs-stationary contrast.
        nominal=self.reference_flow if self.mode=="initial_only" else .5*(self.reference_flow+h.mean(2))
        coords,inside=self.trace(nominal,20)
        valid=self.pull(self.support,coords).clamp(0,1)*inside
        if self.mode=="eulerian":
            grid=self.grid[None,None].expand_as(coords)
        elif self.mode=="opposite":
            grid,_=self.trace(-nominal,20)
        else:grid=coords
        return grid,coords,valid

    def transport(self,h,t):
        grid,coords,valid=self.clocks(h,t)
        dh=tendency(h)
        raw=self.state
        if self.mode=="reset":raw=dh
        elif self.mode in ("trusted","fixed_trust"):
            g=self.confidence
            if self.mode=="fixed_trust":g=g.mean((2,3),keepdim=True)
            raw=g*raw+(1-g)*dh
        incoming=self.pull(raw,grid)
        recent=self.pull(dh,grid)
        return incoming,recent,valid,self.pull(self.confidence,coords[:,-1:])[:,:,0]

    def update_state(self,incoming,v):
        self.state=incoming[:,:,-1] if self.mode=="initial_only" else .5*(incoming[:,:,-1]+tendency(v))

    def step(self,t,w):
        h=self.path.path.strong.h
        p,f=self.path.predict(t,None,"full")
        p=self.path.release(t,p,f,"speed_lead",self.weights,"full")
        b=self.path.path.native.field
        if t and self.support.max()<1.e-5:
            # All observed characteristics have left the aperture. The
            # original calibrated single-path rollout continues normally.
            return p,p,None,p.new_zeros(len(p))
        incoming,recent,valid,next_confidence=self.transport(h,t)
        def slopes(a):
            z=torch.cat((h[:,:,-4:],a),2)
            return (z[:,:,4:]-z[:,:,:-4])/4
        dp=slopes(p)
        db=slopes(b)
        if self.mode=="initial_only":
            # Open-loop tendency extrapolation sees no later velocity or draw.
            data=(incoming,incoming*0,incoming*0)
        else:data=(incoming-dp,recent-dp,db-dp)
        def integrate(a):
            return (a*valid).cumsum(2)*valid
        ac=self.initial_wave if self.mode=="initial_only" else wave(p)
        total=valid.sum(2,keepdim=True).clamp_min(1.e-15)
        def supported_wave(value):
            mean=(value*valid).sum(2,keepdim=True)/total
            return valid*(value-mean)
        basis=supported_wave(ac)
        axes=(2,3,4)
        den=(basis*ac).sum(axes,keepdim=True).clamp_min(1.e-15)
        def project(value):
            d=supported_wave(integrate(value))
            return d-basis*(d*ac).sum(axes,keepdim=True)/den
        features=torch.stack([project(v) for v in data],-1)
        q=h.new_zeros(len(h),2)
        q[:,int(t>=60)]=1
        change=torch.zeros_like(p)
        if t and w is not None:
            change=torch.einsum("bctyxk,cqk,bq->bctyx",features,w,q)
            cap=self.radius/change.square().mean((2,3,4),keepdim=True).clamp_min(1e-16).sqrt()
            change=change*cap.clamp(max=1)
        v=p if not t else (p+change).contiguous()
        # Blend in the new actually issued tendency. The support map and
        # stored estimate move together, suppressing unsupported inflow.
        self.update_state(incoming,v)
        self.confidence=next_confidence
        self.support=valid[:,:,-1]
        self.path.path.strong.h=v
        return v,p,(features,q),valid.mean((1,2,3,4))


class Moments:
    def __init__(self):
        self.xx=torch.zeros(2,2,3,3,device="cuda",dtype=torch.float64)
        self.xy=torch.zeros(2,2,3,device="cuda",dtype=torch.float64)

    def add(self,f,q,y,m):
        z=f.flatten(2,-2)
        gram=z.transpose(-1,-2)@z
        rhs=(z.transpose(-1,-2)@y.flatten(2).unsqueeze(-1)).squeeze(-1)
        self.xx+=torch.einsum("bcij,bq,b->cqij",gram,q,m)
        self.xy+=torch.einsum("bci,bq,b->cqi",rhs,q,m)

    def solve(self):
        d=self.xx.diagonal(dim1=-2,dim2=-1)
        return torch.linalg.solve(self.xx+torch.diag_embed(.15*d+.01*d.mean(-1,keepdim=True)+1e-8),self.xy.unsqueeze(-1)).squeeze(-1).float()


@torch.inference_mode()
def run(mode,task,seed,h,model_type=Aperture,family="aperture_transport"):
    target=ROOT/"weights"/f"{family}_{mode}_s{seed}.pt"
    fitting=task=="fit"
    data=Episodes("dipred","fit" if fitting else "dev")
    rows=data.cases(h,"fit" if fitting else "dev",seed)
    counts=pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    elapsed=time.perf_counter()
    w=None if fitting else torch.load(target,map_location="cuda")["w"]
    model=model_type(mode)
    for ep in range(2 if fitting else 1):
        stats=Moments()
        out=[]
        for batch in groups(rows,5):
            s=data.load(batch,h)
            x=s[:,:,:20].contiguous()
            model.begin(x,h,[r["group"] for r in batch] if fitting else None)
            mass=x.new_tensor([1/counts[r["re"]] for r in batch])
            for t in range(0,h,20):
                v,p,f,coverage=model.step(t,w)
                y=s[:,:,20+t:40+t]
                if fitting:
                    if t and f is not None:stats.add(*f,wave(y-p),mass)
                else:
                    record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                    for i,row in enumerate(out[-len(batch):]):
                        d=v[i]-p[i]
                        row.update(signed_work=float((d*(y[i]-p[i])).mean()),increment_energy=float(d.square().mean()),
                                   valid_area=float(coverage[i]),conditional_base_mse=float((y[i]-p[i]).square().mean()))
        if fitting:
            w=stats.solve()
            torch.save(dict(w=w.cpu(),mode=mode,seed=seed,epochs=ep+1,source_files=sorted({r["file"] for r in rows}),
                            seconds=time.perf_counter()-elapsed),target)
            print("fit aperture",mode,ep+1,round(time.perf_counter()-elapsed,1),flush=True)
        else:
            d=pd.DataFrame(out)
            d.to_csv(ROOT/"results/matched"/f"{family}_dev_{h}_{mode}_s{seed}.csv.gz",index=False)
            d["direct"]=2*d.signed_work-d.increment_energy
            for lo,hi in [(21,40),(41,80),(21,200),(161,200)]:
                a=d[(d.t>=lo-1)&(d.t<hi)].groupby(["condition","file"])[["mse","direct","valid_area"]].mean().groupby("condition").mean().mean()
                print("development",mode,lo,hi,a.to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--modes",nargs="+",choices=MODES,default=["ordered"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=200)
    args=p.parse_args()
    configure("cuda")
    for m in args.modes:run(m,args.task,args.seed,args.horizon)
