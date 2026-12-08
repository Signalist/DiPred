"""Equal-budget message passing and residual geometry factorial controls."""
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from reliability.backbone import configure
from .data import OUT, correction, panel, simple
from .screen import MODELS

ARMS = ("local","state","local_geom","state_geom","state_random")
TIMES = (100,300,600)


class FrameHead(nn.Module):
    def __init__(self, arm,width=12):
        super().__init__()
        self.arm=arm
        self.encode=nn.Sequential(nn.Conv2d(8,width,3,padding=1),nn.SiLU(),
                                  nn.Conv2d(width,width,1),nn.SiLU())
        self.output=nn.Conv2d(width,2,1)
        self.decay=nn.Parameter(torch.linspace(-1.,1.,width))
        self.mix=nn.Parameter(torch.ones(width)*.25)
        nn.init.zeros_(self.output.bias)
        nn.init.normal_(self.output.weight,std=.01)

    def forward(self,h,b,d,intervention=None):
        n,_,t,ny,nx=h.shape
        anchor=h[:,:,-1:]
        ctx=torch.cat([h-anchor,b-anchor,d,anchor.expand_as(h)-h.mean(2,keepdim=True)],dim=1)/.02
        enc=self.encode(ctx.transpose(1,2).reshape(n*t,8,ny,nx))
        u=enc.reshape(n,t,-1,ny,nx).transpose(1,2)
        pos=torch.arange(t,device=b.device)
        dist=pos[:,None]-pos
        signed=(self.decay.tanh()[:,None,None]**dist.abs()).to(u.dtype)
        future=torch.arange(len(self.decay),device=b.device)[:,None,None]%2==1
        transfer=signed*torch.where(future,dist<0,dist>0)
        if self.arm.startswith("local"):
            # Same learnable decay and readout, no other input frames in the messages.
            msg=u*transfer.sum(2)[None,:,:,None,None]
        else:
            source=u
            if intervention=="shuffle":
                order=(pos*7+3)%t
                source=u[:,:,order]
            msg=torch.einsum("dts,bdsij->bdtij",transfer,source)
        if intervention=="mask":
            msg=torch.zeros_like(msg)
        z=u+self.mix[None,:,None,None,None]*msg
        out=self.output(z.transpose(1,2).reshape(n*t,-1,ny,nx))
        return out.reshape(n,t,2,ny,nx).transpose(1,2)*.02,z


def geometry(z):
    t=z.transpose(1,2).flatten(2)
    t=F.normalize(t,dim=2,eps=1e-8)
    return t @ t.transpose(1,2)


def bank(role,spec):
    h,b,y,meta=panel(role)
    with torch.no_grad():
        d=torch.cat([correction(spec,x,p) for x,p in zip(h.split(16),b.split(16))])
    return h,b,d,y-(b+d)


@torch.no_grad()
def measure(model,bank,intervention=None):
    mets=[]
    for x,p,d,e in zip(*(a.split(8) for a in bank)):
        out,z=model(x,p,d,intervention)
        g=geometry(z)
        eig=torch.linalg.eigvalsh(g).clamp_min(0)
        v=eig/eig.sum(1,keepdim=True).clamp_min(1e-20)
        mets.append(torch.stack([(e-out).square().mean((1,2,3,4)),
                                 (g-geometry(e)).square().mean((1,2)),
                                 (-(v*v.clamp_min(1e-12).log()).sum(1)).exp(),
                                 (out-out.mean(2,keepdim=True)).square().mean((1,2,3,4))],dim=1))
    return dict(zip(("mse","geometry_mse","effective_rank","dynamic_power"),torch.cat(mets).mean(0).tolist()))


def train(seed):
    spec=simple(seed)
    fit=bank("fit",spec); val=bank("calibration",spec)
    rows=[]
    for arm in ARMS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=FrameHead(arm).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
        best=float("inf")
        begin=time.perf_counter()
        for step in range(1,max(TIMES)+1):
            idx=rng.integers(len(fit[0]),size=8)
            i,j=rng.integers(0,17),rng.integers(0,41)
            x,p,d,e=[z[idx,:,:,i:i+16,j:j+24] for z in fit]
            out,z=model(x,p,d)
            loss=((e-out)/.02)[:,:,:,1:-1,1:-1].square().mean()
            if arm.endswith(("geom","random")):
                gram=geometry(e)
                if arm.endswith("random"):
                    order=torch.randperm(20,device=e.device)
                    gram=gram[:,order][:,:,order]
                loss=loss+.05*(geometry(z)-gram).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            if step in TIMES:
                metrics=measure(model,val)
                rows.append(dict(arm=arm,seed=seed,step=step,intervention="trained",seconds=time.perf_counter()-begin,
                                 parameters=sum(p.numel() for p in model.parameters()),**metrics))
                if metrics["mse"]<best:
                    best=metrics["mse"]
                    torch.save(dict(arm=arm,model=model.state_dict(),step=step),MODELS/f"neural-{arm}-{seed}.pt")
        model.load_state_dict(torch.load(MODELS/f"neural-{arm}-{seed}.pt")["model"])
        for mode in ("mask","shuffle"):
            rows.append(dict(arm=arm,seed=seed,intervention=mode,**measure(model,val,mode)))
        pd.DataFrame(rows).to_csv(OUT/f"neural-{seed}.csv",index=False)
        print(arm,seed,best,flush=True)


if __name__=="__main__":
    configure()
    for seed in map(int,sys.argv[1:]):
        train(seed)
