"""Learn which measured velocity tendency to transport from source-only continuation evidence."""
import argparse
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .aperture_transport import Aperture, run, tendency
from .data import Episodes, ROOT, groups
from wake_audit.evaluate import configure

RATES=((0.,0.),(.5,.5),(1.,1.),(1.5,1.5),(1.,0.),(.5,1.5))
ARMS=("learned","likelihood","uniform","relabel","reset","mean_velocity")
ASSET=ROOT/"weights/motion_likelihood_s42.pt"


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2*len(RATES)+4,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,len(RATES),1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,f):
        return (-2*f[:,:len(RATES)]+self.net(f)).softmax(1)


class Evidence:
    def __init__(self,device):
        yy,xx=torch.meshgrid(torch.linspace(-1,1,32,device=device),torch.linspace(-1,1,64,device=device),indexing="ij")
        self.grid=torch.stack((xx,yy),-1)
        self.unit=torch.tensor([2/63,-2/31],device=device)[None,:,None,None]*(.02/.003421664)
        self.rates=torch.tensor(RATES,device=device)[None,:,:,None,None]

    def paths(self,flow,steps):
        n,k=len(flow),len(RATES)
        velocities=(flow[:,None]*self.rates).reshape(n*k,2,32,64)
        grid,valid=Aperture.trace(self,velocities,steps)
        return grid.reshape(n,k,steps,32,64,2),valid.reshape(n,k,1,steps,32,64)

    def pull(self,fields,coords):
        n,k,steps=coords.shape[:3]
        z=Aperture.pull(fields.flatten(0,1),coords.flatten(0,1))
        return z.reshape(n,k,fields.size(2),steps,32,64)

    def replicated(self,v):
        return v[:,None].expand(-1,len(RATES),-1,-1,-1)

    def make(self,x):
        n=len(x)
        flow=x.mean(2)
        grid,inside=self.paths(flow,6)
        changes=(x[:,:,2:]-x[:,:,:-2])/2
        losses=[]
        for lag in (3,6):
            src=changes[:,:,:-lag].flatten(1,2)
            adv=self.pull(self.replicated(src),grid[:,:,lag-1:lag])[:,:,:,0]
            dst=changes[:,:,lag:].flatten(1,2)[:,None]
            sq=(adv-dst).square().mean(2)
            size=(adv.square().mean(2)+dst.square().mean(2))
            pool=lambda v:F.avg_pool2d(v,7,stride=1,padding=3,count_include_pad=False)
            val=pool(sq)/(pool(size)+1e-10)
            valid=inside[:,:,0,lag-1]
            losses.append(torch.where(valid.bool(),val,2.).clamp(0,3))
        ac=(x-x.mean(2,keepdim=True)).square().mean(2).clamp_min(1.e-12).sqrt()
        scale=x.square().mean((1,2,3,4)).clamp_min(1e-8).sqrt()[:,None,None,None]
        return torch.cat((*losses,flow/scale,(ac/scale+.001).log()/4),1)


@torch.inference_mode()
def pairs():
    data=Episodes("dipred","fit")
    rows=[]
    for r in data.rows:
        gen=np.random.default_rng(956+sum(map(ord,r["file"])))
        # Dense source starts, with no future measurement used at deployment.
        for a,b in zip(np.linspace(0,r["frames"]-50,17,dtype=int)[:-1],np.linspace(0,r["frames"]-50,17,dtype=int)[1:]):
            rows.append(dict(r,start=int(gen.integers(a,max(a+1,b)))))
    ev=Evidence("cuda")
    features=[]
    messages=[]
    targets=[]
    for batch in groups(rows,6):
        seq=data.load(batch,28)
        x=seq[:,:,:20]
        features.append(ev.make(x).cpu())
        grid,valid=ev.paths(x.mean(2),24)
        ids=[3,11,23]
        d=tendency(x)
        support=valid[:,:,:,ids]
        values=ev.pull(ev.replicated(d),grid[:,:,ids])*support
        tgt=torch.stack([tendency(seq[:,:,:h+21]) for h in ids],2)
        # Train on signed tendencies; stationary background is removed by
        # construction, and overall velocity scale cannot predict the label.
        sc=d.square().mean((1,2,3)).clamp_min(1.e-8).sqrt()
        messages.append((values/sc[:,None,None,None,None,None]).half().cpu())
        targets.append((tgt/sc[:,None,None,None,None]).half().cpu())
    return torch.cat(features),torch.cat(messages),torch.cat(targets),rows


def fit_router():
    begin=time.perf_counter()
    torch.manual_seed(42)
    features,messages,targets,rows=pairs()
    net=Router().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002)
    for it in range(650):
        idx=torch.randint(len(rows),(12,))
        f=features[idx].cuda()
        vals=messages[idx].cuda().float()
        y=targets[idx].cuda().float()
        prob=net(f)
        pred=(prob[:,:,None,None]*vals).sum(1)
        loss=F.smooth_l1_loss(pred,y,beta=.7)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.save(dict(weights=net.state_dict(),rates=RATES,source_files=sorted({r["file"] for r in rows}),updates=650,
                    time_extent_frames=[4,12,24],seconds=time.perf_counter()-begin),ASSET)
    print("learned tendency transport",len(rows),"source origins",round(time.perf_counter()-begin,1),flush=True)


class MotionDistribution(Aperture):
    def __init__(self,mode):
        super().__init__(mode)
        self.ev=Evidence("cuda")
        self.net=Router().cuda().eval()
        self.net.load_state_dict(torch.load(ASSET,map_location="cuda")["weights"])

    def begin(self,x,horizon,excluded):
        super().begin(x,horizon,excluded)
        f=self.ev.make(x)
        if self.mode=="uniform":
            prob=torch.ones_like(f[:,:len(RATES)])/len(RATES)
        elif self.mode=="likelihood":
            prob=(-2*f[:,:len(RATES)]).softmax(1)
        else:
            prob=self.net(f)
            if self.mode=="relabel":prob=prob.roll(2,1)
        self.mass=prob[:,:,None]
        self.branch_states=self.ev.replicated(self.state)
        self.measured_prob=prob
        self.next_branches=None

    def transport(self,h,t):
        flow=.5*(self.reference_flow+h.mean(2))
        if self.mode=="mean_velocity":
            velocity=(self.measured_prob[:,:,None]*self.ev.rates).sum(1)*flow
            grid,valid=self.trace(velocity,20)
            valid=valid*self.pull(self.support,grid)
            return self.pull(self.state,grid),self.pull(tendency(h),grid),valid,self.confidence
        grid,valid=self.ev.paths(flow,20)
        dh=self.ev.replicated(tendency(h))
        state=dh if self.mode=="reset" else self.branch_states
        # Pull probability-weighted state, keeping each physical branch's
        # history. Normalize only after removing trajectories that left the image.
        mass=self.ev.pull(self.mass,grid)*valid
        total=mass.sum(1)
        merged=self.ev.pull(state*self.mass,grid)*valid
        current=self.ev.pull(dh*self.mass,grid)*valid
        self.next_branches=merged[:,:,:,-1]/mass[:,:,:,-1].clamp_min(1e-12)
        self.mass=mass[:,:,:,-1]/total[:,:,-1].clamp_min(1.)[:,None]
        return merged.sum(1)/total.clamp_min(1e-12),current.sum(1)/total.clamp_min(1e-12),total.clamp(max=1),self.confidence

    def update_state(self,incoming,v):
        if self.mode=="mean_velocity":return super().update_state(incoming,v)
        self.branch_states=.5*(self.next_branches+tendency(v)[:,None])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("router","fit","score"))
    p.add_argument("--modes",nargs="+",choices=ARMS,default=["learned"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--horizon",type=int,default=200)
    args=p.parse_args()
    configure("cuda")
    if args.task=="router":fit_router()
    else:
        for m in args.modes:run(m,args.task,args.seed,args.horizon,MotionDistribution,"motion_likelihood")
