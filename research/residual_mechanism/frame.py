"""One forecast frame in, one corrected frame out, with stride-one history updates."""
import argparse
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .train import CFG,DEVICE,HERE,OUT,setup,sync
from . import long_data
from .panels import CACHE,array_hash
from research.structured_residual.core import Native
from research.dy_residual.data import digest,read_json,save_json

FRAME=read_json(HERE/"frame_protocol.json")


class FrameCorrector(nn.Module):
    def __init__(self,kind,mean,std):
        super().__init__()
        self.kind=kind
        self.register_buffer("mean",mean.reshape(1,2,1,1).clone())
        self.register_buffer("std",std.reshape(1,2,1,1).clone())
        self.net=nn.Sequential(nn.Conv2d(2,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,padding=1),
                               nn.SiLU(),nn.Conv2d(8,2,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,b):
        q=self.net((b-self.mean)/self.std)
        if self.kind=="FrameDirect":
            return .02*q
        if self.kind!="FrameTangent":
            raise ValueError(self.kind)
        coeff=F.interpolate(F.avg_pool2d(q,4),scale_factor=4,mode="nearest")
        dy,dx=torch.gradient(b,dim=(-2,-1))
        return coeff[:,:1]*dy+coeff[:,1:]*dx


@torch.no_grad()
def rollout(native,head,h,first,horizon=200):
    ctx=h
    raw_frames,issued=[],[]
    for j in range(horizon):
        b=first if j==0 else native(ctx)[:,:,0]
        field=b if head is None else b+head(b)
        raw_frames.append(b)
        issued.append(field)
        ctx=torch.cat((ctx[:,:,1:],field.unsqueeze(2)),dim=2)
    return torch.stack(raw_frames,2),torch.stack(issued,2)


def cache(role):
    if role=="assessment":
        assert read_json(OUT/"frame-freeze.json")["protocol"]==digest(HERE/"frame_protocol.json")
    (h,b,y),cases=long_data.load(role)
    native=Native(device=DEVICE)
    start=time.perf_counter()
    blocks=[]
    for a,first in zip(h.split(12),b[:,:,0].split(12)):
        _,z=rollout(native,None,a.to(DEVICE),first.to(DEVICE))
        blocks.append(z.cpu())
    raw=torch.cat(blocks)
    p=CACHE/("frame-"+role+".pt")
    torch.save(raw,p)
    save_json(OUT/("frame-"+role+"-cache.json"),dict(sha256=digest(p),base_sha256=array_hash(raw),
         trajectories=len({c["file"] for c in cases}),windows=len(cases),extra_backbone_batches=native.calls,
         seconds=time.perf_counter()-start))
    print("cached stride 1",role,len(h),"windows",flush=True)


def raw_block(role):
    p=CACHE/("frame-"+role+".pt")
    assert digest(p)==read_json(OUT/("frame-"+role+"-cache.json"))["sha256"]
    return torch.load(p)


@torch.no_grad()
def score_raw(head,raw,y):
    total=0.
    for b,t in zip(raw.split(128),y.split(128)):
        total+=float((t.double()-b.double()-head(b).double()).square().mean())*len(b)
    return total/len(raw)


def train(seed):
    native=Native(device=DEVICE)
    blocks=[]
    for role in ("fit","selection"):
        (_,_,y),_=long_data.load(role)
        b=raw_block(role)
        blocks.append([v.transpose(1,2).flatten(0,1).contiguous().to(DEVICE) for v in (b,y)])
    folder=OUT/"frame"/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(seed)
    stream=rng.integers(len(blocks[0][0]),size=(CFG["steps"],CFG["batch"]))
    methods={}
    for name in FRAME["models"]:
        torch.manual_seed(seed)
        net=FrameCorrector(name,native.mean,native.std).to(DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["steps"],eta_min=CFG["end_lr"])
        best=float("inf")
        seconds=0.
        hist=[]
        for j,idx in enumerate(stream,1):
            if j==1 or j-1 in FRAME["selection"]:
                sync()
                tic=time.perf_counter()
            b,y=[v[idx] for v in blocks[0]]
            opt.zero_grad(set_to_none=True)
            ((b+net(b)-y)/CFG["unit"]).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["grad_clip"])
            opt.step()
            sched.step()
            if j in FRAME["selection"]:
                sync()
                seconds+=time.perf_counter()-tic
                val=score_raw(net,*blocks[1])
                fit=score_raw(net,*(v[::20] for v in blocks[0]))
                hist.append(dict(step=j,selection=val,fit_systematic=fit))
                if val<best:
                    step,best=j,val
                    torch.save(net.state_dict(),folder/(name+".pt"))
        methods[name]=dict(selected=step,selection=best,seconds=seconds,history=hist,
                           parameters=sum(p.numel() for p in net.parameters()),frames=stream.size,
                           sha256=digest(folder/(name+".pt")))
        print("frame",seed,name,step,best,flush=True)
    save_json(folder/"training.json",dict(seed=seed,methods=methods))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["cache","train"])
    p.add_argument("items",nargs="+")
    args=p.parse_args()
    setup()
    for item in args.items:
        cache(item) if args.action=="cache" else train(int(item))
